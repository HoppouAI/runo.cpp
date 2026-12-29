// hspe pitch model at 100 Hz, its convolutions run on the gpu and the small recurrent layer on the cpu
#pragma once

#include "dsp.h"
#include "net.h"

#include <functional>

namespace hsvc {

struct Pitch {
    static constexpr int kBands = 286, kNotes = 219, kChannels = 24, kGru = 96, kWindow = 3000, kContext = 60;
    static constexpr int kSizes[3] = { 480, 960, 1920 };

    const Weights &    w;
    std::vector<Fft>   fft;
    std::vector<float> window[3], bank[3], turn_cos, turn_sin, centers, log_centers, pool;
    std::vector<std::pair<int, int>> span[3];
    struct Gru {
        std::vector<float> r, b;
    } gru[2];

    mutable struct Scratch {
        std::vector<float> x, body;
    } room;

    explicit Pitch(const Weights & weights) : w(weights) {
        for (int i = 0; i < 3; i++) {
            fft.emplace_back(kSizes[i]);
            window[i]      = w.floats("pitch.window." + std::to_string(i));
            bank[i]        = w.floats("pitch.lin2log_" + std::to_string(i));
            const int bins = kSizes[i] / 2 + 1;
            for (int b = 0; b < kBands; b++) {
                int lo = bins, hi = 0;
                for (int k = 0; k < bins; k++)
                    if (bank[i][(size_t) b * bins + k] != 0) {
                        lo = std::min(lo, k);
                        hi = k + 1;
                    }
                span[i].push_back({ lo, hi });
            }
        }
        turn_cos    = w.floats("pitch.turn_cos");
        turn_sin    = w.floats("pitch.turn_sin");
        centers     = w.floats("pitch.pitch_bin_centers");
        log_centers = w.floats("pitch.log_pitch_centers");
        pool        = w.floats("pitch.band_pool");
        for (int d = 0; d < 2; d++) {
            const std::string p = d ? "pitch.gru.bwd." : "pitch.gru.fwd.";
            gru[d]              = { w.floats(p + "r"), w.floats(p + "b") };
        }
    }

    // f0 is 0 where nothing is sung
    void run(Device & dev, const std::vector<float> & wav, int frames, std::vector<float> & f0, std::vector<float> & conf, const std::function<void(double)> & step) const {
        const int n = std::max(1, (int) (wav.size() / 160));
        f0.clear();
        conf.clear();
        for (int s = 0; s < n; s += kWindow) {
            const int                end = std::min(n, s + kWindow), left = std::max(0, s - kContext);
            const size_t             from = (size_t) left * 160, to = end < n ? std::min(wav.size(), (size_t) (end + kContext) * 160) : wav.size();
            const std::vector<float> part(wav.begin() + (int64_t) from, wav.begin() + (int64_t) to);
            std::vector<float>       p, c;
            part_run(dev, part, p, c);
            f0.insert(f0.end(), p.begin() + (s - left), p.begin() + (end - left));
            conf.insert(conf.end(), c.begin() + (s - left), c.begin() + (end - left));
            step((double) end / n);
        }
        for (size_t i = 0; i < f0.size(); i++)
            if (conf[i] < 0.5f || f0[i] < kLow || f0[i] > kHigh) f0[i] = 0;
        f0.resize(frames, f0.back());
        conf.resize(frames, conf.back());
    }

  private:
    static constexpr float kLow = 50.0f, kHigh = 2000.0f;

    struct Bands {
        std::vector<float> mag[3], rms[3], c, s;  // mag, c and s are [frames][bands]
    };

    std::vector<Cpx> spectrum(const std::vector<float> & wav, int which, int T) const {
        const int        n = kSizes[which], bins = n / 2 + 1;
        std::vector<Cpx> out((size_t) T * bins);
        parallel_for((T + 1) / 2, [&, n, bins](int p0, int p1) {
            std::vector<Cpx> in(n), tmp(n);
            for (int p = p0; p < p1; p++) {
                const int f   = p * 2;
                const bool two = f + 1 < T;
                for (int i = 0; i < n; i++) {
                    const int64_t a = (int64_t) f * 160 - n / 2 + i, b = a + 160;
                    in[i] = { a >= 0 && a < (int64_t) wav.size() ? wav[a] * window[which][i] : 0.0f, two && b >= 0 && b < (int64_t) wav.size() ? wav[b] * window[which][i] : 0.0f };
                }
                fft_pair(fft[which], in, tmp, out.data() + (size_t) f * bins, two ? out.data() + (size_t) (f + 1) * bins : nullptr);
            }
        }, 8);
        return out;
    }

    float band(int which, int b, const float * x) const {
        const float * row = bank[which].data() + (size_t) b * (kSizes[which] / 2 + 1);
        float         sum = 0;
        for (int k = span[which][b].first; k < span[which][b].second; k++) sum += row[k] * x[k];
        return sum;
    }

    Bands bands(const std::vector<float> & wav, int T) const {
        Bands out;
        for (int i = 0; i < 3; i++) {
            const int              bins = kSizes[i] / 2 + 1;
            const std::vector<Cpx> spec = spectrum(wav, i, T);
            std::vector<float>     mag(spec.size());
            out.mag[i].resize((size_t) T * kBands);
            out.rms[i].resize(T);
            parallel_for(T, [&, i, bins](int t0, int t1) {
                for (int t = t0; t < t1; t++) {
                    double sum = 0;
                    for (int k = 0; k < bins; k++) {
                        const Cpx x                   = spec[(size_t) t * bins + k];
                        mag[(size_t) t * bins + k] = std::sqrt(x.re * x.re + x.im * x.im + 1e-16f);
                    }
                    for (int b = 0; b < kBands; b++) {
                        const float m                        = band(i, b, mag.data() + (size_t) t * bins);
                        out.mag[i][(size_t) t * kBands + b] = m;
                        sum += (double) m * m;
                    }
                    out.rms[i][t] = (float) std::sqrt(sum / kBands + 1e-12);
                }
            }, 32);
            if (i != 1) continue;
            // how far each partial turned since the frame before, against the turn its band centre expects
            std::vector<float> dc(spec.size()), ds(spec.size());
            parallel_for(T, [&](int t0, int t1) {
                for (int t = t0; t < t1; t++)
                    for (int k = 0; k < bins; k++) {
                        const size_t at = (size_t) t * bins + k, was = (size_t) std::max(0, t - 1) * bins + k;
                        const Cpx    a = spec[was], b = spec[at];
                        const float  d = std::max(mag[was], mag[at]) + 1e-7f;
                        dc[at]         = (a.re * b.re + a.im * b.im) / d;
                        ds[at]         = (a.re * b.im - a.im * b.re) / d;
                    }
            }, 32);
            out.c.resize((size_t) T * kBands);
            out.s.resize((size_t) T * kBands);
            parallel_for(T, [&](int t0, int t1) {
                std::vector<float> c(bins), s(bins);
                for (int t = t0; t < t1; t++) {
                    const size_t a = (size_t) std::min(T - 1, std::max(t, 1)) * bins, b = (size_t) std::min(t + 1, T - 1) * bins;
                    for (int k = 0; k < bins; k++) {
                        c[k] = 0.5f * (dc[a + k] + dc[b + k]);
                        s[k] = 0.5f * (ds[a + k] + ds[b + k]);
                    }
                    for (int e = 0; e < kBands; e++) {
                        const float d  = out.mag[1][(size_t) t * kBands + e] + 1e-4f * out.rms[1][t] + 1e-7f;
                        const float bc = band(1, e, c.data()) / d, bs = band(1, e, s.data()) / d;
                        out.c[(size_t) t * kBands + e] = std::clamp(bc * turn_cos[e] + bs * turn_sin[e], -1.0f, 1.0f);
                        out.s[(size_t) t * kBands + e] = std::clamp(bs * turn_cos[e] - bc * turn_sin[e], -1.0f, 1.0f);
                    }
                }
            }, 32);
        }
        return out;
    }

    void part_run(Device & dev, const std::vector<float> & wav, std::vector<float> & pitch, std::vector<float> & conf) const {
        static const int octaves[11] = { 0, 36, 57, 72, 84, 93, 108, 120, 129, 137, 144 }, turns[5] = { 0, 36, 72, 93, 108 };
        const int        T           = std::max(1, (int) (wav.size() / 160));
        const Bands      b           = bands(wav, T);
        const int        inputs      = 11 * 3 + 5 * 2;
        // every channel is the same spectrum shifted so the harmonics of a note land on that note
        std::vector<float> & x = room.x, & body = room.body;
        x.resize((size_t) inputs * kNotes * T);
        parallel_for(inputs, [&](int c0, int c1) {
            for (int c = c0; c < c1; c++) {
                const bool    level = c < 33;
                const int     shift = level ? octaves[c / 3] : turns[(c - 33) / 2], kind = level ? c % 3 : (c - 33) % 2;
                const float * src   = level ? b.mag[kind].data() : kind ? b.s.data() : b.c.data();
                for (int f = 0; f < kNotes; f++) {
                    const int e   = f + shift - 36;
                    float *   out = x.data() + ((size_t) c * kNotes + f) * T;
                    if (e < 0 || e >= kBands) {
                        std::fill(out, out + T, 0.0f);
                        continue;
                    }
                    for (int t = 0; t < T; t++) {
                        const float v = src[(size_t) t * kBands + e];
                        out[t]        = level ? std::log(v / (b.rms[kind][t] + 1e-7f) + 1e-4f) : v;
                    }
                }
            }
        });
        std::vector<float> fed[2];
        {
            Graph          g(dev);
            ggml_context * c    = g.ctx;
            auto           get  = [&](const std::string & n) { return w.get("pitch." + n); };
            auto           pw   = [&](ggml_tensor * h, const std::string & n) { return ggml_add(c, ggml_conv_2d(c, get(n + ".weight"), h, 1, 1, 0, 0, 1, 1), g.per_channel(get(n + ".bias"))); };
            auto           freq = [&](ggml_tensor * h, const std::string & n, int d) {
                ggml_tensor * k = get(n + ".weight");
                return ggml_conv_2d_dw_direct(c, k, h, 1, 1, 0, (int) (k->ne[1] / 2) * d, 1, d);
            };
            auto time = [&](ggml_tensor * h, const std::string & n, int d) {
                ggml_tensor * k = get(n + ".conv.weight");
                return ggml_add(c, ggml_conv_2d_dw_direct(c, k, h, 1, 1, (int) (k->ne[0] / 2) * d, 0, d, 1), g.per_channel(get(n + ".conv.bias")));
            };
            ggml_tensor * h = ggml_relu(c, pw(g.input(x.data(), GGML_TYPE_F32, T, kNotes, inputs), "stem_pw"));
            h               = ggml_relu(c, time(freq(h, "stem_dwf", 1), "stem_dwt", 1));
            static const int df[6] = { 1, 36, 1, 2, 36, 1 }, dt[6] = { 1, 1, 2, 4, 8, 2 };
            for (int i = 0; i < 6; i++) {
                const std::string p = "blocks." + std::to_string(i) + ".";
                ggml_tensor *     y = pw(ggml_relu(c, time(freq(h, p + "dw_freq", df[i]), p + "dw_time", dt[i])), p + "pw");
                if (i == 3) {
                    ggml_tensor * mean = ggml_pool_2d(c, y, GGML_OP_POOL_AVG, 1, kNotes, 1, kNotes, 0, 0), * most = ggml_pool_2d(c, y, GGML_OP_POOL_MAX, 1, kNotes, 1, kNotes, 0, 0);
                    ggml_tensor * k = get(p + "film_net.0.conv.weight"), * k2 = get(p + "film_net.2.weight");
                    ggml_tensor * f = ggml_reshape_2d(c, ggml_concat(c, mean, most, 2), T, 2 * kChannels);
                    ggml_tensor * im = ggml_im2col(c, k, f, 1, 0, 8, 0, 4, 0, false, GGML_TYPE_F32);
                    f = g.linear(ggml_reshape_2d(c, im, im->ne[0], im->ne[1]), ggml_reshape_2d(c, k, k->ne[0] * k->ne[1], k->ne[2]), get(p + "film_net.0.conv.bias"));
                    f = g.linear(ggml_relu(c, f), ggml_reshape_2d(c, k2, k2->ne[1], k2->ne[2]), get(p + "film_net.2.bias"));
                    f = ggml_reshape_3d(c, g.swap(f), T, 1, 2 * kChannels);
                    ggml_tensor * scale = ggml_view_3d(c, f, T, 1, kChannels, f->nb[1], f->nb[2], 0), * shift = ggml_view_3d(c, f, T, 1, kChannels, f->nb[1], f->nb[2], kChannels * f->nb[2]);
                    y = ggml_add(c, ggml_add(c, y, ggml_mul(c, y, ggml_scale(c, ggml_tanh(c, ggml_cont(c, scale)), 0.5f))), ggml_cont(c, shift));
                }
                h = ggml_relu(c, ggml_add(c, h, y));
            }
            ggml_tensor * k = get("bigru.down.0.weight");
            ggml_tensor * d = ggml_relu(c, ggml_add(c, ggml_conv_2d(c, k, h, 1, 4, 0, 2, 1, 1), g.per_channel(get("bigru.down.0.bias"))));
            d               = g.swap(ggml_reshape_2d(c, d, T, d->ne[1] * d->ne[2]));
            ggml_tensor * wf = ggml_mul_mat(c, get("gru.fwd.w"), d), * wb = ggml_mul_mat(c, get("gru.bwd.w"), d);
            g.run({ h, wf, wb });
            Graph::read(h, body);
            fed[0] = Graph::read(wf);
            fed[1] = Graph::read(wb);
        }
        std::vector<float> states((size_t) T * 2 * kGru);
        parallel_for(2, [&](int d0, int d1) {
            for (int d = d0; d < d1; d++) recur(d, T, fed[d], states);
        });
        std::vector<float> logits, heard;
        {
            Graph          g(dev);
            ggml_context * c   = g.ctx;
            auto           get = [&](const std::string & n) { return w.get("pitch." + n); };
            ggml_tensor *  h   = g.input(body.data(), GGML_TYPE_F32, T, kNotes, kChannels);
            ggml_tensor *  s   = ggml_relu(c, g.linear(g.input(states.data(), GGML_TYPE_F32, 2 * kGru, T), get("bigru.proj.weight"), get("bigru.proj.0.bias")));
            s                  = ggml_reshape_3d(c, g.swap(s), T, s->ne[0] / kChannels, kChannels);
            s                  = ggml_interpolate(c, s, T, kNotes, kChannels, 1, GGML_SCALE_MODE_BILINEAR);
            s                  = ggml_add(c, ggml_mul(c, s, g.per_channel(get("bigru.bn.scale"))), g.per_channel(get("bigru.bn.shift")));
            h                  = ggml_relu(c, ggml_add(c, h, s));
            h                  = ggml_relu(c, ggml_add(c, ggml_conv_2d(c, get("proj_pw.weight"), h, 1, 1, 0, 0, 1, 1), g.per_channel(get("proj_pw.bias"))));
            h                  = ggml_relu(c, ggml_add(c, ggml_conv_2d_dw_direct(c, get("proj_dw.weight"), h, 1, 1, 0, 2, 1, 1), g.per_channel(get("proj_dw.bias"))));
            ggml_tensor * a    = ggml_add(c, ggml_conv_2d(c, get("pitch_head.weight"), h, 1, 1, 0, 0, 1, 1), get("pitch_head.bias"));
            ggml_tensor * q    = ggml_add(c, ggml_conv_2d(c, get("conf_freq_conv.weight"), h, 1, 1, 0, 2, 1, 1), g.per_channel(get("conf_freq_conv.bias")));
            g.run({ a, q });
            logits = Graph::read(a);
            heard  = Graph::read(q);
        }
        decide(b, logits, heard, T, pitch, conf);
        for (int t = 0; t < T; t++) {
            float peak = 0;
            for (size_t i = (size_t) t * 160; i < std::min(wav.size(), (size_t) (t + 1) * 160); i++) peak = std::max(peak, std::fabs(wav[i]));
            if (peak < 1e-3f) conf[t] = 0;
            conf[t] = std::clamp(conf[t], 0.0f, 1.0f);
        }
    }

    // onnx gru with linear_before_reset, gates ordered z r h
    void recur(int d, int T, const std::vector<float> & fed, std::vector<float> & out) const {
        const float *      r = gru[d].r.data(), * b = gru[d].b.data();
        std::vector<float> h(kGru, 0.0f), z(kGru);
        auto               dot = [&](int row) {
            float sum = 0;
            for (int i = 0; i < kGru; i++) sum += r[(size_t) row * kGru + i] * h[i];
            return sum + b[3 * kGru + row];
        };
        auto sig = [](float v) { return 1.0f / (1.0f + std::exp(-v)); };
        std::vector<float> next(kGru);
        for (int i = 0; i < T; i++) {
            const int     t = d ? T - 1 - i : i;
            const float * x = fed.data() + (size_t) t * 3 * kGru;
            for (int k = 0; k < kGru; k++) {
                const float zk = sig(x[k] + b[k] + dot(k)), rk = sig(x[kGru + k] + b[kGru + k] + dot(kGru + k));
                const float hk = std::tanh(x[2 * kGru + k] + b[2 * kGru + k] + rk * dot(2 * kGru + k));
                next[k]        = (1 - zk) * hk + zk * h[k];
            }
            h = next;
            std::copy(h.begin(), h.end(), out.begin() + (int64_t) (((size_t) t * 2 + d) * kGru));
        }
    }

    // out = conv(x) + bias over time, [channels][frames]
    std::vector<float> conv(const std::vector<float> & x, int T, const std::string & name, int dilation) const {
        const std::string p = "pitch." + name;
        ggml_tensor *     k = w.get(p + ".weight");
        const int         size = (int) k->ne[0], in = (int) k->ne[1], count = (int) k->ne[2], pad = size / 2 * dilation;
        const std::vector<float> kern = w.floats(p + ".weight"), bias = w.floats(p + ".bias");
        std::vector<float>       out((size_t) count * T);
        for (int o = 0; o < count; o++) {
            float * y = out.data() + (size_t) o * T;
            std::fill(y, y + T, bias[o]);
            for (int c = 0; c < in; c++)
                for (int j = 0; j < size; j++) {
                    const float   v = kern[((size_t) o * in + c) * size + j];
                    const int     off = j * dilation - pad;
                    const float * s = x.data() + (size_t) c * T;
                    for (int t = std::max(0, -off); t < std::min(T, T - off); t++) y[t] += v * s[t + off];
                }
        }
        return out;
    }

    void decide(const Bands & b, const std::vector<float> & logits, const std::vector<float> & heard, int T, std::vector<float> & pitch, std::vector<float> & conf) const {
        std::vector<float> x((size_t) 31 * T);
        std::vector<char>  inside(T);
        pitch.assign(T, 0.0f);
        parallel_for(T, [&](int t0, int t1) {
            std::vector<float> z(kNotes), p(kNotes), lp(kNotes);
            for (int t = t0; t < t1; t++) {
                double sum = 0, mean = 0;
                float  top = -1e30f;
                int    best = 0, allowed = -1;
                for (int f = 0; f < kNotes; f++) {
                    z[f] = logits[(size_t) f * T + t];
                    mean += z[f];
                    if (z[f] > top) {
                        top  = z[f];
                        best = f;
                    }
                    if (centers[f] >= kLow && centers[f] <= kHigh && (allowed < 0 || z[f] > z[allowed])) allowed = f;
                }
                for (int f = 0; f < kNotes; f++) sum += std::exp((double) z[f] - top);
                for (int f = 0; f < kNotes; f++) {
                    lp[f] = (float) (z[f] - top - std::log(sum));
                    p[f]  = std::exp(lp[f]);
                }
                auto ok   = [&](int f) { return f >= 0 && f < kNotes && centers[f] >= kLow && centers[f] <= kHigh; };
                inside[t] = ok(best);
                double weight = 0, note = 0;
                for (int f = allowed - 1; f <= allowed + 1; f++) {
                    if (!ok(f)) continue;
                    const double v = std::exp((double) z[f] - z[allowed]);
                    weight += v;
                    note += v * log_centers[f];
                }
                pitch[t]  = (float) std::exp(note / weight);
                int  c    = 0;
                auto push = [&](double v) { x[(size_t) c++ * T + t] = (float) v; };
                for (int kind = 0; kind < 2; kind++)
                    for (int ch = 0; ch < 8; ch++) {
                        double total = 0, most = -1e30;
                        for (int f = 0; f < kNotes; f++) {
                            const float v = heard[((size_t) ch * kNotes + f) * T + t];
                            total += (double) v * p[f];
                            most = std::max(most, (double) v);
                        }
                        push(kind ? most : total);
                    }
                double entropy = 0, octave = 0, fifth = 0;
                for (int f = 0; f < kNotes; f++) {
                    entropy += (double) p[f] * lp[f];
                    if (f + 36 < kNotes) octave += (double) p[f] * p[f + 36];
                    if (f + 21 < kNotes) fifth += (double) p[f] * p[f + 21];
                }
                push(entropy);
                push(0.1 * (top - mean / kNotes));
                push(octave);
                push(fifth);
                for (int i = 0; i < 3; i++) push(std::log(b.rms[i][t] + 1e-8));
                std::vector<double> logs(kBands);
                for (int i = 0; i < 3; i++) {
                    double lsum = 0, total = 0;
                    for (int e = 0; e < kBands; e++) {
                        const double m = b.mag[i][(size_t) t * kBands + e], l = std::log(m + 1e-8);
                        if (i == 1) logs[e] = l;
                        lsum += l;
                        total += m;
                    }
                    push(std::clamp(std::exp(lsum / kBands) / (total / kBands + 1e-8), 0.0, 1.0));
                }
                for (int i = 0; i < 3; i++) {
                    double total = 0;
                    for (int e = 0; e < kBands; e++) total += pool[(size_t) i * kBands + e] * logs[e];
                    push(total);
                }
                double total = 1e-8, steady = 0, along = 0;
                for (int e = 0; e < kBands; e++) {
                    const size_t at = (size_t) t * kBands + e;
                    const double m = b.mag[1][at], cs = b.c[at], sn = b.s[at];
                    total += m;
                    steady += m * std::sqrt(cs * cs + sn * sn + 1e-12);
                    along += m * cs;
                }
                push(steady / total);
                push(along / total);
            }
        }, 32);
        auto relu = [](std::vector<float> v) {
            for (float & a : v) a = std::max(0.0f, a);
            return v;
        };
        x    = relu(conv(x, T, "conf1.conv", 1));
        x    = relu(conv(x, T, "conf2.conv", 2));
        x    = relu(conv(x, T, "conf3.conv", 4));
        conf = conv(x, T, "correctness_out", 1);
        for (int t = 0; t < T; t++) conf[t] = inside[t] ? 1.0f / (1.0f + std::exp(-conf[t])) : 0.0f;
    }
};

}  // namespace hsvc
