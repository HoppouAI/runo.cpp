#pragma once
// dit-generate.h: seeded noise, the flow solver and one DiT generation
//
// Reference: acemusic/backend/pytorch/dit_noise.py (noise), dit_sampling.py (solver)
// and dit.py (AceMusicFlashDiT.generate). The solver keeps the state as the pair (x0, eps)
// whose model input is (1 - t) * x0 + t * eps, in float32, with times in double.

#include "dit.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

// PyTorch's float32 erfinv (aten/src/ATen/native/Math.h, calc_erfinv): a rational
// approximation refined by two Newton steps.
static float dit_erfinv(float y) {
    static const float a[4] = { 0.886226899f, -1.645349621f, 0.914624893f, -0.140543331f };
    static const float b[4] = { -2.118377725f, 1.442710462f, -0.329097515f, 0.012229801f };
    static const float c[4] = { -1.970840454f, -1.624906493f, 3.429567803f, 1.641345311f };
    static const float d[2] = { 3.543889200f, 1.637067800f };
    const float        size = std::fabs(y);
    float              x, z, num, dem;
    if (size <= 0.7f) {
        z   = y * y;
        num = (((a[3] * z + a[2]) * z + a[1]) * z + a[0]);
        dem = ((((b[3] * z + b[2]) * z + b[1]) * z + b[0]) * z + 1.0f);
        x   = y * num / dem;
    } else {
        z   = std::sqrt(-std::log((1.0f - size) / 2.0f));
        num = ((c[3] * z + c[2]) * z + c[1]) * z + c[0];
        dem = (d[1] * z + d[0]) * z + 1.0f;
        x   = std::copysign(num, y) / dem;
    }
    const float slope = 2.0f / (float) std::sqrt(std::acos(-1.0));
    x                 = x - (std::erf(x) - y) / (slope * std::exp(-x * x));
    x                 = x - (std::erf(x) - y) / (slope * std::exp(-x * x));
    return x;
}

// MLX's float32 normal noise for a seed: Threefry2x32-20 on a split counter, then the
// uniform-to-normal transform. Returns [frames, 128].
static std::vector<float> dit_seeded_noise(int frames, uint64_t seed) {
    const uint32_t   half   = (uint32_t) frames * 128 / 2;
    const uint32_t   key_hi = (uint32_t) (seed >> 32), key_lo = (uint32_t) seed;
    const uint32_t   keys[3]         = { key_hi, key_lo, key_hi ^ key_lo ^ 0x1bd11bdaU };
    static const int rotations[2][4] = {
        { 13, 15, 26, 6  },
        { 17, 29, 16, 24 }
    };
    const float        upper    = std::nextafter(1.0f, 0.0f);
    const float        root_two = (float) std::sqrt(2.0);
    std::vector<float> noise((size_t) half * 2);
    for (uint32_t i = 0; i < half; i++) {
        uint32_t pair[2] = { i + key_hi, half + i + key_lo };
        for (int block = 0; block < 5; block++) {
            for (int shift : rotations[block % 2]) {
                pair[0] += pair[1];
                pair[1] = pair[0] ^ ((pair[1] << shift) | (pair[1] >> (32 - shift)));
            }
            pair[0] += keys[(block + 1) % 3];
            pair[1] += keys[(block + 2) % 3] + (uint32_t) block + 1;
        }
        for (int side = 0; side < 2; side++) {
            float uniform                   = (float) pair[side] * 0x1p-32f;
            uniform                         = std::fmin(uniform, upper);
            uniform                         = uniform * 2.0f - upper;
            noise[(size_t) side * half + i] = dit_erfinv(uniform) * root_two;
        }
    }
    return noise;
}

// torch.linspace(1, 0, steps + 1) in float32, then the time shift.
static std::vector<double> flow_times(int steps, float shift) {
    std::vector<double> times(steps + 1);
    const float         step = (0.0f - 1.0f) / (float) steps;
    for (int i = 0; i <= steps; i++) {
        const float u = i < (steps + 1) / 2 ? 1.0f + step * (float) i : 0.0f - step * (float) (steps - i);
        times[i]      = (double) (shift * u / (1.0f + (shift - 1.0f) * u));
    }
    return times;
}

// Weights of the polynomial extrapolation of the velocity over [end, start]; nodes newest first.
static std::vector<double> flow_ab_weights(const std::vector<double> & nodes, double start, double end) {
    const double        middle = (start + end) / 2, half = (start - end) / 2;
    const double        points[2] = { middle - half / std::sqrt(3.0), middle + half / std::sqrt(3.0) };
    std::vector<double> weights(nodes.size());
    for (size_t index = 0; index < nodes.size(); index++) {
        double sum = 0;
        for (double x : points) {
            double value = 1.0;
            for (size_t other = 0; other < nodes.size(); other++) {
                if (other != index) {
                    value *= (x - nodes[other]) / (nodes[index] - nodes[other]);
                }
            }
            sum += value;
        }
        weights[index] = sum / 2;
    }
    return weights;
}

typedef std::vector<float>                                                                 FlowState;
typedef std::function<FlowState(const FlowState & x0, const FlowState & eps, double time)> FlowPredict;

// Integrate from t = 1 to t = 0 with exactly `forwards` calls of `predict`. "euler" takes
// one per interval; "ab3" starts with a midpoint step, then AB2, then variable-step AB3.
static FlowState flow_sample(const std::string & sampler,
                             const FlowPredict & predict,
                             const FlowState &   noise,
                             int                 forwards,
                             float               shift,
                             const FlowState *   init  = nullptr,
                             double              start = 1.0) {
    const bool                                ab3   = sampler == "ab3";
    const bool                                mid   = sampler == "midpoint";
    std::vector<double>                       times = flow_times(ab3 ? forwards - 1 : mid ? forwards / 2 : forwards, shift);
    for (auto & t : times) t *= start;
    const size_t                              n     = noise.size();
    FlowState                                 x0 = init ? *init : FlowState(n, 0.0f), eps = noise, state(n), increment(n);
    std::vector<std::pair<double, FlowState>> history;
    for (size_t index = 0; index + 1 < times.size(); index++) {
        const double time = times[index], step = time - times[index + 1];
        const float  keep = (float) (1 - time), mix = (float) time;
        for (size_t i = 0; i < n; i++) {
            state[i] = keep * x0[i] + mix * eps[i];
        }
        FlowState velocity = predict(x0, eps, time);
        if (mid) {
            // every interval is the midpoint step ab3 only takes first, two passes each
            FlowState a(n), b(n);
            for (size_t i = 0; i < n; i++) {
                a[i] = state[i] - mix * velocity[i];
                b[i] = state[i] + keep * velocity[i];
            }
            increment = predict(a, b, time - step / 2);
        } else if (!ab3) {
            increment = velocity;
        } else if (index == 0) {
            // The midpoint pair evaluates to state - (step / 2) * velocity.
            FlowState a(n), b(n);
            for (size_t i = 0; i < n; i++) {
                a[i] = state[i] - mix * velocity[i];
                b[i] = state[i] + keep * velocity[i];
            }
            increment = predict(a, b, time - step / 2);
            history.insert(history.begin(), { time, velocity });
        } else {
            history.insert(history.begin(), { time, velocity });
            if (history.size() > 3) {
                history.pop_back();
            }
            std::vector<double> nodes;
            for (auto & entry : history) {
                nodes.push_back(entry.first);
            }
            const std::vector<double> weights = flow_ab_weights(nodes, time, time - step);
            std::fill(increment.begin(), increment.end(), 0.0f);
            for (size_t j = 0; j < weights.size(); j++) {
                const float weight = (float) weights[j];
                for (size_t i = 0; i < n; i++) {
                    increment[i] += weight * history[j].second[i];
                }
            }
        }
        for (size_t i = 0; i < n; i++) {
            x0[i]  = state[i] - mix * increment[i];
            eps[i] = state[i] + keep * increment[i];
        }
    }
    return x0;
}

static double flow_er_scale(double x) {
    return x * (std::exp(std::pow(x, 0.3)) + 10.0);
}

// er sde 3 like comfy's er_sde and the yue2 one, one pass per step, x0 = x - t v
static FlowState flow_sample_er_sde(const FlowPredict & predict, const FlowState & noise, int steps, float shift, uint64_t seed,
                                    const FlowState * init = nullptr, double start = 1.0) {
    std::vector<double> times = flow_times(steps, shift);
    for (auto & t : times) t *= start;
    const size_t n = noise.size();
    const int    rows = (int) (n / 128), pts = 200;
    FlowState    state(n), x0(n), old_x0(n), d(n), old_d(n);
    for (size_t i = 0; i < n; i++) {
        state[i] = (float) ((1 - start) * (init ? (*init)[i] : 0.0f) + start * noise[i]);
    }
    std::vector<double> lam(times.size());
    for (size_t i = 0; i < times.size(); i++) {
        const double t = std::min(times[i], 1.0 - 1e-4);
        lam[i]         = t / (1.0 - t);
    }
    for (int i = 0; i < steps; i++) {
        const double t = times[i], t_next = times[i + 1];
        FlowState    v = predict(state, state, t);
        for (size_t k = 0; k < n; k++) {
            x0[k] = state[k] - (float) t * v[k];
        }
        if (t_next <= 0.0) {
            return x0;
        }
        const double ls = lam[i], lt = lam[i + 1];
        const double a_s = 1.0 - std::min(t, 1.0 - 1e-4), a_t = 1.0 - t_next;
        const double r = flow_er_scale(lt) / flow_er_scale(ls);
        const double c_x = a_t / a_s * r, c_0 = a_t * (1.0 - r);
        for (size_t k = 0; k < n; k++) {
            state[k] = (float) (c_x * state[k] + c_0 * x0[k]);
        }
        const int stage = std::min(3, i + 1);
        if (stage >= 2) {
            const double dl = lt - ls, h = -dl / pts;
            double       s = 0.0, s_u = 0.0;
            for (int p = 0; p < pts; p++) {
                const double pos = lt + p * h, sc = flow_er_scale(pos);
                s += 1.0 / sc;
                s_u += (pos - ls) / sc;
            }
            s *= h;
            s_u *= h;
            const double c_d = a_t * (dl + s * flow_er_scale(lt));
            const double inv = 1.0 / (ls - lam[i - 1]);
            for (size_t k = 0; k < n; k++) {
                d[k] = (float) ((x0[k] - old_x0[k]) * inv);
                state[k] += (float) (c_d * d[k]);
            }
            if (stage >= 3) {
                const double c_u = a_t * (dl * dl / 2.0 + s_u * flow_er_scale(lt));
                const double inv_u = 2.0 / (ls - lam[i - 2]);
                for (size_t k = 0; k < n; k++) {
                    state[k] += (float) (c_u * (d[k] - old_d[k]) * inv_u);
                }
            }
            old_d.swap(d);
        }
        const double       sigma = std::sqrt(std::max(0.0, lt * lt - ls * ls * r * r)) * a_t;
        const FlowState    eps   = dit_seeded_noise(rows, seed + 0x9e3779b9ULL * (uint64_t) (i + 1));
        for (size_t k = 0; k < n; k++) {
            state[k] += (float) sigma * eps[k];
        }
        old_x0.swap(x0);
    }
    return state;
}

struct DitRequest {
    std::vector<int32_t> music_tokens;   // one token per frame
    std::vector<float>   prompt, lyric;  // encoder outputs
    std::vector<float>   reference;      // [rows, 128]: latents of the frames already generated
    std::vector<float>   tail;           // [rows, 128]: latents held at the end of the window, for repaints
    std::vector<float>   noise;         // [frames, 128], or empty to draw it from the seed
    uint64_t             seed;
    int                  redo, steps;    // steps counts solver intervals
    std::string          sampler;        // "ab3", "midpoint", "er_sde", "euler16" or "euler50"
    bool                 full_context;   // denoise a whole song instead of one streaming window
    std::vector<float>   init;           // [frames, 128] start latent, empty starts from pure noise
    float                init_noise = 1.0f;
};

// Denoise one music-token sequence: [frames, 128].
static std::vector<float> dit_generate(Dit * m, const DitRequest & r) {
    const int frames = (int) r.music_tokens.size(), window = 768;
    // The full-song recipe repeats the final token and adds one silence row for odd lengths.
    const int padded    = frames + (r.full_context ? frames % 2 : 0);
    const int reference = (int) (r.reference.size() / 128), head_redo = std::min(reference, r.redo), locked = reference - head_redo;
    const int tail = std::min(frames, (int) (r.tail.size() / 128)), tail_redo = std::min(tail, r.redo);
    const int tail_at = frames - tail, tail_held = tail_at + tail_redo;

    DitCondition c;
    c.prompt = r.prompt;
    c.lyric  = r.lyric;
    c.frames = padded;
    c.source.resize((size_t) padded * 128);
    c.mask.resize(padded);
    c.marks.resize(padded);
    c.codes.resize(padded);
    for (int i = 0; i < padded; i++) {
        std::copy_n(m->silence + (size_t) (i % m->silence_rows) * 128, 128, c.source.begin() + (size_t) i * 128);
        c.mask[i]  = i < frames;
        // Time ids mark every fifth frame.
        c.marks[i] = i % 5 == 0 ? std::min(i / 5 + 1, m->time_marks - 1) : 0;
        c.codes[i] = r.music_tokens[std::min(i, frames - 1)];
    }

    std::vector<float> noise = r.noise;
    if (noise.empty()) {
        noise = dit_seeded_noise(r.full_context ? frames : std::max(window, frames), r.seed);
    }
    noise.resize((size_t) frames * 128);
    FlowState initial = noise;
    initial.insert(initial.end(), c.source.begin() + (size_t) frames * 128, c.source.end());

    FlowState   value(initial.size());
    FlowPredict predict = [&](const FlowState & x0, const FlowState & eps, double time) {
        const float keep = (float) (1 - time), mix = (float) time;
        for (size_t i = 0; i < value.size(); i++) {
            const bool held = i < (size_t) locked * 128;
            const bool late = tail && i >= (size_t) tail_held * 128 && i < (size_t) frames * 128;
            const float known = held ? r.reference[i] : late ? r.tail[i - (size_t) tail_at * 128] : 0.0f;
            value[i] = keep * (held || late ? known : x0[i]) + mix * (held || late ? noise[i] : eps[i]);
        }
        std::copy(c.source.begin() + (size_t) frames * 128, c.source.end(), value.begin() + (size_t) frames * 128);
        FlowState velocity(value.size());
        dit_velocity(m, c, value.data(), (float) time, velocity.data());
        return velocity;
    };

    const bool ab3     = r.sampler == "ab3";
    const bool mid     = r.sampler == "midpoint";
    const bool seeded  = !r.init.empty() && r.init_noise < 1.0f;
    FlowState  start_x = c.source;
    if (seeded) std::copy_n(r.init.begin(), std::min(r.init.size(), (size_t) frames * 128), start_x.begin());
    const double start = seeded ? std::clamp((double) r.init_noise, 0.01, 1.0) : 1.0;
    FlowState    result = r.sampler == "er_sde" ? flow_sample_er_sde(predict, initial, r.steps, m->shift, r.seed, seeded ? &start_x : nullptr, start)
                                                : flow_sample(ab3 ? "ab3" : mid ? "midpoint" : "euler", predict, initial, ab3 ? r.steps + 1 : mid ? r.steps * 2 : r.steps,
                                                              m->shift, seeded ? &start_x : nullptr, start);
    result.resize((size_t) frames * 128);
    std::copy_n(r.reference.begin(), (size_t) locked * 128, result.begin());
    // The redone frames fade from the previous window's latents into the new ones.
    for (int row = 0; row < head_redo; row++) {
        const float blend = head_redo > 1 ? (float) row / (float) (head_redo - 1) : 0.0f;
        for (int i = 0; i < 128; i++) {
            const size_t at = (size_t) (locked + row) * 128 + i;
            result[at]      = r.reference[at] + blend * (result[at] - r.reference[at]);
        }
    }
    // the held tail is copied back and the rows before it fade from the new frames into it
    for (int row = 0; row < tail; row++) {
        const float to_tail = row >= tail_redo ? 1.0f : tail_redo > 1 ? (float) row / (float) (tail_redo - 1) : 1.0f;
        for (int i = 0; i < 128; i++) {
            const size_t at = (size_t) (tail_at + row) * 128 + i;
            const float  t  = r.tail[(size_t) row * 128 + i];
            result[at]      = result[at] + to_tail * (t - result[at]);
        }
    }
    return result;
}
