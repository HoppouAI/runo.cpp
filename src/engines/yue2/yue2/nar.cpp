#include "yue2/nar.h"

#include "common/backend.h"
#include "common/log.h"
#include "common/rng.h"
#include "common/weights.h"
#include "yue2/prompt.h"

#include <algorithm>
#include <cmath>

namespace yue2 {

namespace {

double clamped_logit(double t) {
    if (t <= 0.0) {
        return -20.0;
    }
    if (t >= 1.0) {
        return 20.0;
    }
    return std::max(-20.0, std::min(20.0, log(t / (1.0 - t))));
}

float shifted_time(double raw, float shift) {
    double sig = 1.0 / (1.0 + exp(-raw));
    return (float) (shift * sig / (1.0 + (shift - 1.0) * sig));
}

int steps_for(int steps, double span) {
    return span <= 1e-6 ? 0 : std::max(1, (int) std::ceil(steps * span - 1e-4));
}

class ChunkSolver {
  public:
    ChunkSolver(MotEngine & engine, int frames, float shift)
        : engine_(engine), frames_(frames), n_(frames + 2), latent_(engine.model().hparams().latent_dim), shift_(shift), pos_store_(1) {}

    bool init(std::string * err) {
        pos_embd_ = pos_store_.add_f32("nar_pos", { engine_.model().hparams().n_embd, n_ }, sinusoidal_positions(n_, engine_.model().hparams().n_embd));
        x_.assign((size_t) n_ * latent_, 0.0f);
        return pos_store_.alloc(backend().main(), err);
    }

    bool prefill(const std::vector<int32_t> & tokens, int cache, const CancelFn & cancelled, std::string * err) {
        return engine_.reserve((int) tokens.size() + n_, err, cache) && engine_.prefill(tokens, cancelled, err, cache);
    }

    bool velocity(const std::vector<float> & state, double t, int cache, int pos_base, std::vector<float> & out, std::string * err) {
        std::copy(state.begin(), state.end(), x_.begin() + latent_);
        if (!engine_.velocity(x_.data(), n_, shifted_time(clamped_logit(t), shift_), pos_embd_, raw_, pos_base, cache)) {
            if (err) *err = "nar velocity forward failed";
            return false;
        }
        out.assign(raw_.begin() + latent_, raw_.begin() + latent_ + (size_t) frames_ * latent_);
        return true;
    }

    size_t size() const { return (size_t) frames_ * latent_; }

  private:
    MotEngine &          engine_;
    int                  frames_;
    int                  n_;
    int                  latent_;
    float                shift_;
    WeightStore          pos_store_;
    struct ggml_tensor * pos_embd_ = nullptr;
    std::vector<float>   x_;
    std::vector<float>   raw_;
};

bool cancelled_now(const CancelFn & cancelled, std::string * err) {
    if (cancelled && cancelled()) {
        if (err) *err = "cancelled";
        return true;
    }
    return false;
}

// midpoint ode from t_start down to 0 against cache 0
using PinFn = std::function<void(std::vector<float> &, double)>;

bool solve_plain(ChunkSolver & solver, std::vector<float> & state, double t_start, int steps, int pos_base, const CancelFn & cancelled,
                 const std::function<void()> & step_done, std::string * err, int cache = 0, const PinFn * pin = nullptr) {
    std::vector<float> mid(state.size());
    std::vector<float> v;
    const double       dt = t_start / std::max(1, steps);
    for (int step = 0; step < steps; step++) {
        if (cancelled_now(cancelled, err)) {
            return false;
        }
        const double t = t_start - step * dt;
        if (pin) {
            (*pin)(state, t);
        }
        if (!solver.velocity(state, t, cache, pos_base, v, err)) {
            return false;
        }
        for (size_t i = 0; i < state.size(); i++) {
            mid[i] = state[i] - v[i] * (float) (dt / 2);
        }
        if (pin) {
            (*pin)(mid, t - dt / 2);
        }
        if (!solver.velocity(mid, t - dt / 2, cache, pos_base, v, err)) {
            return false;
        }
        for (size_t i = 0; i < state.size(); i++) {
            state[i] -= v[i] * (float) dt;
        }
        step_done();
    }
    if (pin) {
        (*pin)(state, 0.0);
    }
    return true;
}

double er_scale(double x) {
    return x * (std::exp(std::pow(x, 0.3)) + 10.0);
}

// 3 stage er sde like comfy's er_sde, x0 = x - t v, lambda = t / (1 - t)
bool solve_er_sde(ChunkSolver & solver, std::vector<float> & state, double t_start, int steps, int pos_base, Rng & rng,
                  const CancelFn & cancelled, const std::function<void()> & step_done, std::string * err, int cache = 0,
                  const PinFn * pin = nullptr) {
    if (steps <= 0) {
        if (pin) {
            (*pin)(state, 0.0);
        }
        return true;
    }
    const size_t       size = state.size();
    const int          n    = steps;
    const int          pts  = 200;
    std::vector<float> v, x0(size), old_x0(size), d(size), old_d(size), eps(size);
    std::vector<double> lam(n + 1);
    for (int i = 0; i <= n; i++) {
        const double t = i == n ? 0.0 : std::min(t_start - i * t_start / n, 1.0 - 1e-4);
        lam[i]         = t / (1.0 - t);
    }
    for (int i = 0; i < n; i++) {
        if (cancelled_now(cancelled, err)) {
            return false;
        }
        const double t      = t_start - i * t_start / n;
        const double t_next = i + 1 == n ? 0.0 : t_start - (i + 1) * t_start / n;
        if (pin) {
            (*pin)(state, t);
        }
        if (!solver.velocity(state, t, cache, pos_base, v, err)) {
            return false;
        }
        for (size_t k = 0; k < size; k++) {
            x0[k] = state[k] - (float) t * v[k];
        }
        if (t_next <= 0.0) {
            state = x0;
            step_done();
            break;
        }
        const double ls = lam[i], lt = lam[i + 1];
        const double a_s = 1.0 - std::min(t, 1.0 - 1e-4), a_t = 1.0 - t_next;
        const double r   = er_scale(lt) / er_scale(ls);
        const double c_x = a_t / a_s * r, c_0 = a_t * (1.0 - r);
        for (size_t k = 0; k < size; k++) {
            state[k] = (float) (c_x * state[k] + c_0 * x0[k]);
        }
        const int stage = std::min(3, i + 1);
        if (stage >= 2) {
            const double dl = lt - ls, h = -dl / pts;
            double       s = 0.0, s_u = 0.0;
            for (int p = 0; p < pts; p++) {
                const double pos = lt + p * h, sc = er_scale(pos);
                s += 1.0 / sc;
                s_u += (pos - ls) / sc;
            }
            s *= h;
            s_u *= h;
            const double c_d = a_t * (dl + s * er_scale(lt));
            const double inv = 1.0 / (ls - lam[i - 1]);
            for (size_t k = 0; k < size; k++) {
                d[k] = (float) ((x0[k] - old_x0[k]) * inv);
                state[k] += (float) (c_d * d[k]);
            }
            if (stage >= 3) {
                const double c_u   = a_t * (dl * dl / 2.0 + s_u * er_scale(lt));
                const double inv_u = 2.0 / (ls - lam[i - 2]);
                for (size_t k = 0; k < size; k++) {
                    state[k] += (float) (c_u * (d[k] - old_d[k]) * inv_u);
                }
            }
            old_d.swap(d);
        }
        const double sigma = std::sqrt(std::max(0.0, lt * lt - ls * ls * r * r)) * a_t;
        rng.fill_normal(eps.data(), size);
        for (size_t k = 0; k < size; k++) {
            state[k] += (float) sigma * eps[k];
        }
        old_x0.swap(x0);
        step_done();
    }
    if (pin) {
        (*pin)(state, 0.0);
    }
    return true;
}

bool solve(bool er_sde, ChunkSolver & solver, std::vector<float> & state, double t_start, int steps, int pos_base, Rng & rng,
           const CancelFn & cancelled, const std::function<void()> & step_done, std::string * err, int cache = 0, const PinFn * pin = nullptr) {
    if (er_sde) {
        return solve_er_sde(solver, state, t_start, steps, pos_base, rng, cancelled, step_done, err, cache, pin);
    }
    return solve_plain(solver, state, t_start, steps, pos_base, cancelled, step_done, err, cache, pin);
}

// flow edit: only the gap between the target prompt (cache 0) and the source prompt (cache 1) moves the latents
bool solve_edit(ChunkSolver & solver, const float * src, std::vector<float> & z, double t_hi, double t_lo, int steps, int pos_tar, int pos_src,
                Rng & rng, const CancelFn & cancelled, const std::function<void()> & step_done, std::string * err) {
    const size_t       size = solver.size();
    std::vector<float> eps(size), zs(size), zt(size), v_tar, v_src;
    z.assign(src, src + size);
    const double dt = (t_hi - t_lo) / std::max(1, steps);
    for (int step = 0; step < steps; step++) {
        if (cancelled_now(cancelled, err)) {
            return false;
        }
        const double t = t_hi - step * dt;
        rng.fill_normal(eps.data(), size);
        for (size_t i = 0; i < size; i++) {
            zs[i] = (float) (1.0 - t) * src[i] + (float) t * eps[i];
            zt[i] = z[i] + zs[i] - src[i];
        }
        if (!solver.velocity(zt, t, 0, pos_tar, v_tar, err) || !solver.velocity(zs, t, 1, pos_src, v_src, err)) {
            return false;
        }
        for (size_t i = 0; i < size; i++) {
            z[i] -= (float) dt * (v_tar[i] - v_src[i]);
        }
        step_done();
    }
    return true;
}

bool finite(const std::vector<float> & values, std::string * err) {
    for (float value : values) {
        if (!std::isfinite(value)) {
            if (err) *err = "flow matching produced non finite latents";
            return false;
        }
    }
    return true;
}

}  // namespace

PieceRenderer::PieceRenderer(MotEngine & engine, const std::vector<int32_t> & prefix, const NarOptions & options, uint64_t seed)
    : engine_(engine), prefix_(prefix), options_(options), rng_(seed), sde_rng_(seed ^ 0x5851f42d4c957f2dULL), latent_(engine.model().hparams().latent_dim),
      size_(std::max(1, options.chunk)), held_n_(std::max(0, std::min(options.overlap, std::max(1, options.chunk) - 1))),
      look_(std::max(0, options.lookahead)),
      shift_(engine.model().hparams().time_shift) {}

void PieceRenderer::set_progress(ProgressFn progress, int expected_frames) {
    progress_    = std::move(progress);
    steps_total_ = (expected_frames + size_ - 1) / size_ * options_.steps;
}

bool PieceRenderer::feed(const std::vector<int32_t> & codec, bool final, const CancelFn & cancelled, std::string * err, int limit) {
    const int frames = (int) codec.size();
    int       done   = 0;
    while (next_ < frames && (limit <= 0 || done < limit)) {
        const int end = std::min(frames, next_ + size_);
        if (!final && frames < end + look_) {
            break;
        }
        if (!render(codec, next_, end, cancelled, err)) {
            return false;
        }
        next_    = end;
        settled_ = std::max(settled_, next_ - held_n_);
        done++;
    }
    if (final && next_ >= frames) {
        settled_ = next_;
    }
    return true;
}

// each piece hears only its own codec tokens plus a lookahead it throws away, so its tail is not rendered like a song ending
bool PieceRenderer::render(const std::vector<int32_t> & codec, int begin, int end, const CancelFn & cancelled, std::string * err) {
    const int cache = options_.cache;
    const int lo    = std::max(0, begin - held_n_);
    const int stop  = std::min((int) codec.size(), end + look_);
    const int count = stop - lo;
    const int held  = begin - lo;
    const bool use_ref = options_.ref_codec && options_.ref_latents && !options_.ref_codec->empty() && (options_.ref_every || begin == 0);
    const int  rn      = use_ref ? (int) options_.ref_codec->size() : 0;
    const int  all     = rn + count;
    if (!engine_.reserve((int) prefix_.size() + 2 * all + 4, err, cache)) {
        return false;
    }
    if (!primed_) {
        if (!engine_.prefill(prefix_, cancelled, err, cache)) {
            return false;
        }
        primed_ = true;
    }
    if (noise_.size() < (size_t) stop * latent_) {
        const size_t old = noise_.size();
        noise_.resize((size_t) stop * latent_);
        rng_.fill_normal(noise_.data() + old, noise_.size() - old);
    }
    latents_.resize((size_t) end * latent_, 0.0f);
    engine_.cache(cache).n_used = (int) prefix_.size();
    std::vector<int32_t> tokens;
    for (int i = 0; i < rn; i++) {
        tokens.push_back((*options_.ref_codec)[(size_t) i] + proto::CODEC_OFFSET);
    }
    for (int i = lo; i < stop; i++) {
        tokens.push_back(codec[(size_t) i] + proto::CODEC_OFFSET);
    }
    tokens.push_back(proto::MUSIC_END);
    if (!engine_.extend(tokens, cancelled, err, cache)) {
        return false;
    }
    ChunkSolver solver(engine_, all, shift_);
    if (!solver.init(err)) {
        return false;
    }
    if (rn > 0 && ref_noise_.size() != (size_t) rn * latent_) {
        Rng ref_rng(options_.steps * 7919ULL + 0x2545f4914f6cdd1dULL);
        ref_noise_.resize((size_t) rn * latent_);
        ref_rng.fill_normal(ref_noise_.data(), ref_noise_.size());
    }
    std::vector<float> state;
    state.reserve((size_t) all * latent_);
    if (rn > 0) state.insert(state.end(), ref_noise_.begin(), ref_noise_.end());
    state.insert(state.end(), noise_.begin() + (size_t) lo * latent_, noise_.begin() + (size_t) stop * latent_);
    const float *      fixed = latents_.data() + (size_t) lo * latent_;
    const float *      fresh = noise_.data() + (size_t) lo * latent_;
    const float *      rfix  = rn > 0 ? options_.ref_latents->data() : nullptr;
    const bool         soft  = options_.soft;
    const int          latent = latent_;
    PinFn              pin   = [&](std::vector<float> & s, double t) {
        for (size_t i = 0; i < (size_t) rn * latent; i++) {
            s[i] = (float) t * ref_noise_[i] + (float) (1.0 - t) * rfix[i];
        }
        for (int f = 0; f < held; f++) {
            const float keep = soft ? 1.0f - ((float) f + 0.5f) / (float) held : 1.0f;
            for (int c = 0; c < latent; c++) {
                const size_t i = (size_t) f * latent + c;
                const size_t o = (size_t) (rn + f) * latent + c;
                s[o]           = keep * ((float) t * fresh[i] + (float) (1.0 - t) * fixed[i]) + (1.0f - keep) * s[o];
            }
        }
    };
    auto step_done = [&]() {
        steps_done_++;
        if (progress_) {
            progress_(steps_done_, std::max(steps_total_, steps_done_));
        }
    };
    if (!solve(options_.er_sde, solver, state, 1.0, options_.steps, (int) prefix_.size() + all + 1, sde_rng_, cancelled, step_done, err, cache,
               held + rn > 0 ? &pin : nullptr)) {
        return false;
    }
    if (!finite(state, err)) {
        return false;
    }
    std::copy(state.begin() + (size_t) rn * latent_, state.begin() + (size_t) (rn + end - lo) * latent_, latents_.begin() + (size_t) lo * latent_);
    return true;
}

bool nar_synthesize(MotEngine & engine, const std::vector<int32_t> & prefix, const std::vector<int32_t> & codec, uint64_t seed,
                    const NarOptions & options, const CancelFn & cancelled, const ProgressFn & progress, std::vector<float> & latents,
                    std::string * err) {
    const int latent = engine.model().hparams().latent_dim;
    const int frames = codec.empty() ? options.frames : (int) codec.size();
    if (frames < 1) {
        if (err) *err = "no codec tokens to synthesize";
        return false;
    }
    if (options.init && options.init->size() != (size_t) frames * latent) {
        if (err) *err = "source latents do not match the song length";
        return false;
    }
    for (int32_t c : codec) {
        if (c < 0 || c >= proto::CODEC_SIZE) {
            if (err) *err = "codec token out of range";
            return false;
        }
    }
    const bool  edit      = options.init && options.src_prefix;
    const bool  text_only = options.text_only || codec.empty();
    const float t0        = options.init ? std::max(0.01f, std::min(1.0f, options.t0)) : 1.0f;
    const float t_lo      = edit ? std::max(0.0f, std::min(t0, options.edit_to)) : 0.0f;
    const int   plain     = edit ? 0 : steps_for(options.steps, t0);
    const int   edit_n    = edit ? steps_for(options.steps, t0 - t_lo) : 0;
    const int   tail      = edit ? steps_for(options.steps, t_lo) : 0;
    const int   per_chunk = plain + edit_n + tail;

    int longest = (int) prefix.size();
    if (edit) {
        longest = std::max(longest, (int) options.src_prefix->size());
    }
    std::vector<std::pair<int, int>> ranges = chunk_ranges(frames, longest, options.context);
    if (ranges.empty()) {
        if (err) *err = "prefix leaves no acoustic context";
        return false;
    }
    std::vector<float> noise((size_t) frames * latent);
    Rng                rng(seed);
    rng.fill_normal(noise.data(), noise.size());
    if (options.init && !edit) {
        for (size_t i = 0; i < noise.size(); i++) {
            noise[i] = t0 * noise[i] + (1.0f - t0) * (*options.init)[i];
        }
    }
    Rng edit_rng(seed ^ 0x9e3779b97f4a7c15ULL);
    Rng sde_rng(seed ^ 0x5851f42d4c957f2dULL);
    latents.assign(noise.size(), 0.0f);

    const float shift = engine.model().hparams().time_shift;
    if (options.chunk > 0 && !edit && !options.init && !text_only) {
        PieceRenderer pieces(engine, prefix, options, seed);
        pieces.set_progress(progress, frames);
        LOG_INFO("nar: pieces of %d frames, %d held over from the last one", pieces.piece_frames(), std::min(options.overlap, options.chunk - 1));
        if (!pieces.feed(codec, true, cancelled, err)) {
            return false;
        }
        latents = pieces.latents();
        return true;
    }
    const int   total = (int) ranges.size() * per_chunk;
    int         done  = 0;
    auto        step_done = [&]() {
        done++;
        if (progress) {
            progress(done, total);
        }
    };
    for (size_t c = 0; c < ranges.size(); c++) {
        const int            begin  = ranges[c].first;
        const int            count  = ranges[c].second - begin;
        std::vector<int32_t> tokens = prefix;
        if (!text_only) {
            for (int i = begin; i < begin + count; i++) {
                tokens.push_back(codec[(size_t) i] + proto::CODEC_OFFSET);
            }
            tokens.push_back(proto::MUSIC_END);
        }
        // text only still sits where the codec tokens would have been, thats the layout it was trained on
        const int pos_tar = (int) prefix.size() + count + 1;
        LOG_INFO("nar chunk %zu/%zu: frames %d..%d, ar prefix %zu tokens%s%s", c + 1, ranges.size(), begin, begin + count, tokens.size(),
                 text_only ? ", text only" : "", edit ? ", flow edit" : "");
        ChunkSolver solver(engine, count, shift);
        if (!solver.init(err) || !solver.prefill(tokens, 0, cancelled, err)) {
            return false;
        }
        std::vector<float> state(noise.begin() + (size_t) begin * latent, noise.begin() + (size_t) (begin + count) * latent);
        if (edit) {
            const int pos_src = (int) options.src_prefix->size() + count + 1;
            if (!solver.prefill(*options.src_prefix, 1, cancelled, err)) {
                return false;
            }
            const float *      src = options.init->data() + (size_t) begin * latent;
            std::vector<float> z;
            if (!solve_edit(solver, src, z, t0, t_lo, edit_n, pos_tar, pos_src, edit_rng, cancelled, step_done, err)) {
                return false;
            }
            for (size_t i = 0; i < state.size(); i++) {
                state[i] = z[i] + t_lo * (state[i] - src[i]);
            }
            if (!solve(options.er_sde, solver, state, t_lo, tail, pos_tar, sde_rng, cancelled, step_done, err)) {
                return false;
            }
        } else if (!solve(options.er_sde, solver, state, t0, plain, pos_tar, sde_rng, cancelled, step_done, err)) {
            return false;
        }
        if (!finite(state, err)) {
            return false;
        }
        std::copy(state.begin(), state.end(), latents.begin() + (size_t) begin * latent);
    }
    return true;
}

}  // namespace yue2
