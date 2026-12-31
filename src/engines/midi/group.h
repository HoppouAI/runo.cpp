// sorts the notes of a mix into instruments: a network says which notes belong together, then clusters become named tracks
#pragma once

#include "cluster.h"
#include "notes.h"

#include <array>
#include <map>

namespace runo::midi {

class Grouper {
  public:
    Grouper(const hsvc::Weights & w, hsvc::Device & dev) : w_(w), dev_(dev), shelf_(dev) {
        layers_   = w.u32("dt.g.layers");
        heads_    = w.u32("dt.g.heads");
        lanes_    = w.u32("dt.g.lanes");
        blocks_   = w.u32("dt.g.lane_layers");
        step_     = w.u32("dt.g.step");
        most_     = w.u32("dt.g.max_notes");
        below_    = w.u32("dt.below");
        tau_      = w.f32("dt.g.tau");
        tau2_     = w.f32("dt.g.tau2");
        lam_      = w.f32("dt.g.lam");
        alpha_    = w.f32("dt.g.alpha");
        absorb_   = w.f32("dt.g.absorb");
        share_    = w.f32("dt.g.absorb_frac");
        enough_   = (int) w.f32("dt.g.min_notes");
        refine_   = (int) w.f32("dt.g.refine");
        names_    = w.texts("dt.instruments");
        programs_ = w.ints("dt.programs");
        comb_     = values(w.get("g.comb"));
        const std::vector<int> offsets = w.ints("dt.offsets");
        for (int i = 0; i < blocks_; i++) {
            const std::string p = "g.lane." + std::to_string(i);
            mixes_.push_back(std::make_unique<LaneMix>(w, p, w.u32(("dt." + p + ".dilation").c_str()), offsets, lanes_, 1, shelf_));
            bias_.push_back(w.has(p + ".attn.rel") ? lane_bias(w, p + ".attn.rel", lanes_, shelf_) : nullptr);
        }
        shelf_.fill();
        for (int i = 0; i < 3; i++) {
            head_.push_back(values(w.get("g.track." + std::to_string(i) + ".w")));
            head_bias_.push_back(values(w.get("g.track." + std::to_string(i) + ".b")));
        }
        credit(w.texts("dt.families"));
    }

    // notes and what comes back are on the time axis of the audio the listener heard
    std::vector<Track> run(const Spectrum & sound, const Impression & heard, const std::vector<Note> & notes, const Limits & limits, const Step & step) {
        std::vector<Track> out;
        if (notes.empty()) return out;
        gather(heard, notes, limits);
        predict(sound, step);
        std::vector<std::pair<int, std::vector<int>>> groups = decode();
        std::stable_sort(groups.begin(), groups.end(), [](const auto & a, const auto & b) { return a.second.size() > b.second.size(); });
        for (auto & [k, ids] : groups) out.push_back(track(k, ids));
        return out;
    }

  private:
    static constexpr double kWindow = 24.0, kBefore = 0.5, kAfter = 1.0;
    static constexpr int    kHarmonics = 10, kPoints = 14, kComb = kHarmonics * kPoints + kHarmonics, kEmb = 32;

    // onset, offset, pitch, voice, then what the maps say: onsets, held, held over the note, offsets
    using Facts = std::array<float, 12>;

    struct Window {
        double           t0;
        std::vector<int> ids;
        std::vector<float> emb, probs;
    };

    // what a window's graph wants
    struct Page {
        int                  frames = 0, n = 0;
        std::vector<int>     ids, on, off, lane;
        std::vector<float>   patches, raster, facts, comb, prof, inner, cosines, sines;
        std::vector<int32_t> pitch;
    };

    static float centered(float on, double t0) { return (float) std::clamp(1.0 - std::fabs(((double) on - t0) / kWindow - 0.5) * 2, 0.05, 1.0); }

    void gather(const Impression & m, const std::vector<Note> & notes, const Limits & limits) {
        const int                        T = m.frames;
        std::map<int, std::vector<Note>> own;
        for (const Note & n : read_notes(m, limits)) own[n.pitch].push_back(n);
        std::vector<Note> in = notes;
        for (Note & n : in) {
            double best = 1e9;
            n.voice     = 0;
            for (const Note & o : own[n.pitch]) {
                const double d = std::fabs(o.start - n.start);
                if (d < best) {
                    best    = d;
                    n.voice = d <= 0.1 ? o.voice : 0;
                }
            }
            // just before 0 there is no window that would take it
            n.start = std::max(n.start, 0.0);
            n.end   = std::max(n.end, n.start + 0.02);
        }
        std::stable_sort(in.begin(), in.end(), [](const Note & a, const Note & b) { return a.start != b.start ? a.start < b.start : a.pitch < b.pitch; });
        const int          N = (int) in.size();
        std::vector<Heard> at, over, attack;
        facts_.resize(N);
        for (int i = 0; i < N; i++) {
            const int lane = std::clamp(in[i].pitch - kLowest, 0, kKeys - 1), a = std::clamp(nearest(in[i].start / kFrame), 0, T - 1), b = std::min(std::max((int) std::ceil(in[i].end / kFrame), a + 1), T);
            auto      top  = [&](int map, int t) { return std::max({ m.at(map, std::max(t - 1, 0), lane), m.at(map, t, lane), m.at(map, std::min(t + 1, T - 1), lane) }); };
            auto      mean = [&](int map) {
                double s = 0;
                for (int t = a; t < b; t++) s += m.at(map, t, lane);
                return (float) (s / std::max(1, b - a));
            };
            facts_[i] = { (float) in[i].start, (float) in[i].end, (float) in[i].pitch, (float) in[i].voice, top(kOnset, a), top(kOnset2, a), m.at(kHeld, a, lane), m.at(kHeld2, a, lane), mean(kHeld), mean(kHeld2), top(kOffset, b - 1), top(kOffset2, b - 1) };
            at.push_back({ a, a + 1, lane });
            over.push_back({ a, std::min(b, a + 50), lane });
            attack.push_back({ a, std::min(b, a + 10), lane });
        }
        inner_.assign((size_t) N * 3 * kChannels, 0.0f);
        const std::vector<float> parts[3] = { m.last->means(at), m.last->means(over), m.first->means(attack) };
        for (int p = 0; p < 3; p++)
            for (int i = 0; i < N; i++) {
                const float * x = parts[p].data() + (size_t) i * kChannels;
                float *       o = inner_.data() + ((size_t) i * 3 + p) * kChannels;
                float         top = 1e-6f;
                for (int c = 0; c < kChannels; c++) top = std::max(top, std::fabs(x[c]));
                const float scale = top / 127.0f, back = ggml_fp16_to_fp32(ggml_fp32_to_fp16(scale));
                for (int c = 0; c < kChannels; c++) o[c] = std::clamp(std::nearbyint(x[c] / scale), -127.0f, 127.0f) * back;
            }
    }

    std::vector<Window> windows() const {
        std::vector<Window> out;
        const int           n = (int) facts_.size();
        const double        hop = kWindow / 2, end = facts_.back()[0];
        auto                before = [&](double t) { return (int) (std::lower_bound(facts_.begin(), facts_.end(), t, [](const Facts & f, double v) { return (double) f[0] < v; }) - facts_.begin()); };
        for (double t0 = 0;;) {
            const int a = before(t0), b = before(t0 + kWindow);
            Window    w{ t0, {}, {}, {} };
            for (int i = a; i < std::min(b, a + most_); i++) w.ids.push_back(i);
            if (!w.ids.empty()) out.push_back(std::move(w));
            if (b >= n && a + most_ >= b) break;
            t0 = b - a > most_ ? std::max(t0 + 0.25 * hop, (double) facts_[a + most_ / 2][0]) : t0 + hop;
            if (t0 > end) break;
        }
        return out;
    }

    // slow gain control per bin, then every channel evened out over the window
    Page prepare(const Spectrum & sound, const Window & w) const {
        Page p;
        p.ids = w.ids;
        while (p.ids.size() < 4) p.ids.push_back(w.ids[p.ids.size() % w.ids.size()]);
        const int          N = p.n = (int) p.ids.size(), T = p.frames = (int) ((kBefore + kWindow + kAfter) * 100), bins = sound.bins(), C = sound.channels(), F = Spectrum::kBins;
        std::vector<float> power, x((size_t) T * bins), slow(bins, 0.0f), energy(bins);
        sound.window((int64_t) std::nearbyint((w.t0 - kBefore) * kRate), T, power);
        const float s = 0.025f, tail = s * std::pow(1 - s, 200.0f);
        for (int t = 0; t < T; t++) {
            const float * e = power.data() + (size_t) t * bins, * gone = t >= 200 ? e - (size_t) 200 * bins : nullptr;
            for (int b = 0; b < bins; b++) {
                energy[b] = e[b] + Spectrum::kFloor;
                slow[b]   = std::max(0.0f, (1 - s) * slow[b] + s * energy[b] - (gone ? tail * (gone[b] + Spectrum::kFloor) : 0.0f));
            }
            gain_row(energy.data(), slow.data(), x.data() + (size_t) t * bins, bins);
        }
        std::vector<float> mean(C), spread(C);
        for (int c = 0; c < C; c++) {
            const int from = sound.start(c);
            float     top  = -1e9f;
            auto      each = [&](auto fn) {
                for (int t = 0; t < T; t++) {
                    const float * r = x.data() + (size_t) t * bins + from;
                    for (int f = 0; f < F; f++) fn(r[f]);
                }
            };
            each([&](float v) { top = std::max(top, v); });
            double sum = 0, square = 0, count = 0;
            const float need = top - 12.0f;
            each([&](float v) {
                const double in = v > need ? 1.0 : 0.0;
                count += in;
                sum += in * v;
                square += in * v * v;
            });
            count     = std::max(count, 1.0);
            mean[c]   = (float) (sum / count);
            spread[c] = std::max((float) std::sqrt(std::max(0.0, square / count - (sum / count) * (sum / count))), 0.5f);
        }
        auto even = [&](int c, int t, int f) { return (x[(size_t) t * bins + sound.start(c) + f] - mean[c]) / spread[c]; };

        const int Q = T / step_, wide = 3 * step_ * C;
        p.patches.assign((size_t) wide * lanes_ * Q, 0.0f);
        for (int q = 0; q < Q; q++)
            for (int l = 0; l < lanes_; l++) {
                float * o = p.patches.data() + ((size_t) q * lanes_ + l) * wide;
                for (int c = 0; c < C; c++)
                    for (int i = 0; i < step_; i++)
                        for (int k = 0; k < 3; k++, o++) {
                            const int f = 3 * l - 1 + k;
                            if (f >= 0 && f < F) *o = even(c, q * step_ + i, f);
                        }
            }

        std::vector<int> on(N), off(N), lane(N);
        p.facts.resize((size_t) N * 11);
        p.raster.assign((size_t) (Q + 1) * lanes_ * 4, 0.0f);
        std::vector<Facts> k(N);
        const float        fps = 100.0f / step_;
        for (int i = 0; i < N; i++) {
            Facts & f = k[i] = facts_[p.ids[i]];
            f[0]             = (float) (f[0] - w.t0);
            f[1]             = std::min((float) (f[1] - w.t0), (float) (kWindow + kAfter));
            on[i]            = std::clamp((int) std::nearbyint((f[0] + 0.5f) * 100), 0, T - 1);
            off[i]           = std::max(std::min((int) std::nearbyint((f[1] + 0.5f) * 100), T), on[i] + 1);
            lane[i]          = std::clamp((int) f[2] - kLowest, 0, kKeys - 1);
            float * o        = p.facts.data() + (size_t) i * 11;
            o[0]             = std::log(std::max(f[1] - f[0], 0.01f));
            std::copy(f.begin() + 3, f.end(), o + 1);
            o[10] = f[2] / 64.0f - 1.0f;
            p.pitch.push_back(std::clamp((int) f[2], 0, 127));
            p.on.push_back(std::clamp((int) ((f[0] + 0.5f) * fps), 0, Q - 1));
            p.off.push_back(std::max(std::min((int) ((f[1] + 0.5f) * fps), Q), p.on[i] + 1));
            p.lane.push_back(std::clamp((int) f[2] - kLowest, 0, lanes_ - 1));
            float * a = p.raster.data() + ((size_t) p.on[i] * lanes_ + p.lane[i]) * 4;
            a[0] += 1;
            a[1] += 1;
            a[2] += f[3] > 0.5f ? f[5] : f[4];
            a[3] += f[3] > 0.5f ? 1.0f : 0.0f;
            p.raster[((size_t) p.off[i] * lanes_ + p.lane[i]) * 4 + 1] -= 1;
        }
        for (int q = 1; q < Q; q++)
            for (int l = 0; l < lanes_; l++) p.raster[((size_t) q * lanes_ + l) * 4 + 1] += p.raster[((size_t) (q - 1) * lanes_ + l) * 4 + 1];
        p.raster.resize((size_t) Q * lanes_ * 4);

        comb(sound, p, power, on, off, lane);
        profile(sound, p, even, on, off, lane);
        settle(p);
        const int half = 176 / heads_ / 2;
        p.cosines.resize((size_t) N * half);
        p.sines.resize(p.cosines.size());
        for (int i = 0; i < N; i++)
            for (int j = 0; j < half; j++) {
                const float a = k[i][0] * 10.0f * std::pow(10000.0f, -(float) j / half);
                p.cosines[(size_t) i * half + j] = std::cos(a);
                p.sines[(size_t) i * half + j]   = std::sin(a);
            }
        return p;
    }

    // how loud the harmonics of a note are, notes that share one split its energy
    void comb(const Spectrum & sound, Page & p, const std::vector<float> & power, const std::vector<int> & on, const std::vector<int> & off, const std::vector<int> & lane) const {
        static const int   after[10] = { -2, 0, 2, 4, 8, 12, 16, 24, 32, 48 };
        static const float along[4]  = { 0.25f, 0.5f, 0.75f, 0.95f };
        const int          N = p.n, T = p.frames, bins = sound.bins(), far = sound.far_bins();
        int                shift[kHarmonics];
        for (int h = 0; h < kHarmonics; h++) shift[h] = (int) std::nearbyint(36 * std::log2((double) (h + 1)));
        std::vector<int>   row(far, -1);
        std::vector<float> claimed;
        for (int i = 0; i < N; i++)
            for (int h = 0; h < kHarmonics; h++) {
                const int b = 3 * lane[i] + below_ + shift[h];
                if (b >= far) continue;
                if (row[b] < 0) {
                    row[b] = (int) (claimed.size() / (T + 1));
                    claimed.resize(claimed.size() + T + 1, 0.0f);
                }
                float * r = claimed.data() + (size_t) row[b] * (T + 1);
                r[on[i]] += comb_[h];
                r[off[i]] -= comb_[h];
            }
        for (size_t r = 0; r < claimed.size(); r += T + 1)
            for (int t = 1; t <= T; t++) claimed[r + t] += claimed[r + t - 1];
        p.comb.assign((size_t) N * kComb, 0.0f);
        for (int i = 0; i < N; i++) {
            float * o   = p.comb.data() + (size_t) i * kComb;
            float   top = -1e9f;
            for (int h = 0; h < kHarmonics; h++) {
                const int b = 3 * lane[i] + below_ + shift[h];
                if (b >= far) {
                    top = std::max(top, 0.0f);
                    continue;
                }
                o[kHarmonics * kPoints + h] = 1;
                for (int k = 0; k < kPoints; k++) {
                    const int   t     = std::clamp(k < 10 ? on[i] + after[k] : on[i] + (int) ((float) (off[i] - on[i]) * along[k - 10]), 0, T - 1);
                    const float all   = claimed[(size_t) row[b] * (T + 1) + t] + (t >= on[i] && t < off[i] ? 0.0f : comb_[h]);
                    const float v     = std::log(power[(size_t) t * bins + b] * std::min(1.0f, comb_[h] / std::max(all, 1e-6f)) + 1e-7f);
                    o[h * kPoints + k] = v;
                    top                = std::max(top, v);
                }
            }
            for (int k = 0; k < kHarmonics * kPoints; k++) o[k] = std::max(o[k] - top, -20.0f) / 10.0f;
        }
    }

    template <typename Even>
    void profile(const Spectrum & sound, Page & p, const Even & even, const std::vector<int> & on, const std::vector<int> & off, const std::vector<int> & lane) const {
        const int C = sound.channels();
        p.prof.resize((size_t) p.n * 4 * C);
        for (int i = 0; i < p.n; i++)
            for (int next = 0; next < 2; next++)
                for (int c = 0; c < C; c++) {
                    double sum = 0, square = 0;
                    for (int t = on[i]; t < off[i]; t++) {
                        const double v = even(c, t, std::min(3 * lane[i] + next, Spectrum::kBins - 1));
                        sum += v;
                        square += v * v;
                    }
                    const double n = off[i] - on[i], mean = sum / n;
                    float *      o = p.prof.data() + (size_t) i * 4 * C + next * 2 * C;
                    o[c]           = (float) mean;
                    o[C + c]       = (float) std::sqrt(std::max(0.0, square / n - mean * mean) + 1e-4);
                }
    }

    // what every note of a window has in common says nothing about who plays it
    void settle(Page & p) const {
        const int           N = p.n, D = 3 * kChannels;
        std::vector<double> sum(D, 0.0), square(D, 0.0);
        p.inner.resize((size_t) N * D);
        for (int i = 0; i < N; i++) {
            const float * x = inner_.data() + (size_t) p.ids[i] * D;
            for (int d = 0; d < D; d++) sum[d] += x[d];
        }
        for (double & v : sum) v /= N;
        for (int i = 0; i < N; i++) {
            const float * x = inner_.data() + (size_t) p.ids[i] * D;
            for (int d = 0; d < D; d++) square[d] += (x[d] - sum[d]) * (x[d] - sum[d]);
        }
        for (double & v : square) v = std::max(std::sqrt(v / N), 1e-3);
        for (int i = 0; i < N; i++) {
            const float * x = inner_.data() + (size_t) p.ids[i] * D;
            for (int d = 0; d < D; d++) p.inner[(size_t) i * D + d] = (float) ((x[d] - sum[d]) / square[d]);
        }
    }

    // every note's lane at its onset and over its length
    std::vector<float> read_lanes(const Page & p) {
        const int      Q = p.frames / step_;
        hsvc::Graph    g(dev_);
        Net            n(w_, g);
        ggml_context * c    = g.ctx;
        ggml_tensor *  stem = w_.get("g.stem.w");
        const int64_t  C = stem->ne[3], wide = ggml_nelements(stem) / C;
        ggml_tensor *  x = n.mul(ggml_reshape_2d(c, stem, wide, C), g.input(p.patches.data(), GGML_TYPE_F32, wide, (int64_t) lanes_ * Q));
        x                = ggml_add(c, ggml_add(c, x, w_.get("g.stem.b")), n.linear("g.occ", g.input(p.raster.data(), GGML_TYPE_F32, 4, (int64_t) lanes_ * Q)));
        x                = ggml_reshape_4d(c, x, C, lanes_, 1, Q);
        for (int i = 0; i < blocks_; i++) {
            const std::string at = "g.lane." + std::to_string(i);
            ggml_tensor *     y  = n.linear(at + ".up", n.norm(at + ".ln", n.flat(mixes_[i]->run(n, x)), 1e-6f));
            x                    = n.like(ggml_add(c, n.linear(at + ".out", ggml_gelu_erf(c, y)), n.flat(x)), x);
            if (bias_[i]) x = lane_attention(n, at + ".attn", x, bias_[i]);
        }
        g.run({ x });
        const std::vector<float> all = hsvc::Graph::read(x);
        std::vector<float>       out((size_t) p.n * 2 * C, 0.0f);
        hsvc::parallel_for(p.n, [&](int i0, int i1) {
            for (int i = i0; i < i1; i++) {
                float * o = out.data() + (size_t) i * 2 * C;
                for (int t = p.on[i]; t < p.off[i]; t++) {
                    const float * r = all.data() + ((size_t) t * lanes_ + p.lane[i]) * C;
                    if (t == p.on[i]) std::copy_n(r, C, o);
                    for (int64_t k = 0; k < C; k++) o[C + k] += r[k];
                }
                for (int64_t k = 0; k < C; k++) o[C + k] /= (float) (p.off[i] - p.on[i]);
            }
        }, 64);
        return out;
    }

    void judge(const Page & p, Window & w, std::vector<float> & state) {
        const std::vector<float> lanes = read_lanes(p);
        const int64_t            N = p.n;
        hsvc::Graph              g(dev_);
        Net                      n(w_, g);
        ggml_context *           c   = g.ctx;
        auto                     two = [&](const std::string & at, ggml_tensor * x) { return n.linear(at + ".1", ggml_gelu_erf(c, n.linear(at + ".0", x))); };
        auto                     in  = [&](const std::vector<float> & v) { return g.input(v.data(), GGML_TYPE_F32, (int64_t) v.size() / N, N); };
        ggml_tensor *            x   = ggml_add(c, two("g.note", in(p.facts)), ggml_get_rows(c, w_.get("g.pitch"), g.input(p.pitch.data(), GGML_TYPE_I32, N)));
        x                            = ggml_add(c, x, two("g.comb", in(p.comb)));
        x                            = ggml_add(c, x, two("g.prof", in(p.prof)));
        x                            = ggml_add(c, x, n.linear("g.read", in(lanes)));
        ggml_tensor * inner          = n.norm("g.inner.ln", g.input(p.inner.data(), GGML_TYPE_F32, kChannels, 3 * N));
        x                            = ggml_add(c, x, two("g.inner", ggml_reshape_2d(c, inner, 3 * kChannels, N)));
        x                            = n.norm("g.ln_in", x);
        const int64_t D = x->ne[0], size = D / heads_, half = size / 2;
        ggml_tensor * cs = g.input(p.cosines.data(), GGML_TYPE_F32, half, 1, N), * sn = g.input(p.sines.data(), GGML_TYPE_F32, half, 1, N);
        for (int l = 0; l < layers_; l++) {
            const std::string at  = "g." + std::to_string(l);
            ggml_tensor *     qkv = ggml_reshape_3d(c, n.linear(at + ".qkv", n.norm(at + ".ln1", x)), 3 * D, N, 1);
            auto              part = [&](int i) { return ggml_view_3d(c, qkv, size, heads_, N, size * qkv->nb[0], qkv->nb[1], (size_t) i * D * qkv->nb[0]); };
            ggml_tensor *     o   = n.attend(n.turn(part(0), cs, sn), n.turn(part(1), cs, sn), part(2), nullptr, 1.0f / std::sqrt((float) size), false);
            x                     = ggml_add(c, x, n.linear(at + ".out", n.flat(o)));
            x                     = ggml_add(c, x, n.linear(at + ".down", ggml_gelu_erf(c, n.linear(at + ".up", n.norm(at + ".ln2", x)))));
        }
        x = n.norm("g.ln_out", x);
        std::vector<ggml_tensor *> outs = { ggml_soft_max(c, n.linear("g.inst", x)), n.linear("g.emb", x), x };
        g.run(outs);
        const size_t m = w.ids.size();
        hsvc::Graph::read(outs[0], w.probs);
        hsvc::Graph::read(outs[1], w.emb);
        hsvc::Graph::read(outs[2], state);
        w.probs.resize(m * names_.size());
        w.emb.resize(m * kEmb);
        for (size_t i = 0; i < m; i++) {
            float * e = w.emb.data() + i * kEmb;
            const float by = 1.0f / std::max(std::sqrt(hsvc::dot(e, e, kEmb)), 1e-12f);
            for (int k = 0; k < kEmb; k++) e[k] *= by;
        }
    }

    void predict(const Spectrum & sound, const Step & step) {
        const int N = (int) facts_.size(), K = (int) names_.size(), D = (int) w_.get("g.ln_out.w")->ne[0];
        windows_ = windows();
        emb_     = Rows(N, kEmb);
        probs_   = Rows(N, K);
        state_.assign((size_t) N * D, 0.0f);
        std::vector<float>  best(N, -1.0f);
        std::vector<double> sum(N, 0.0);
        const int           at_once = std::clamp((int) std::thread::hardware_concurrency() / 2, 2, 8);
        for (size_t from = 0; from < windows_.size(); from += at_once) {
            const int         count = (int) std::min<size_t>(at_once, windows_.size() - from);
            std::vector<Page> pages(count);
            hsvc::parallel_for(count, [&](int a, int b) {
                for (int i = a; i < b; i++) pages[i] = prepare(sound, windows_[from + i]);
            });
            for (int i = 0; i < count; i++) {
                Window &           w = windows_[from + i];
                std::vector<float> state;
                judge(pages[i], w, state);
                for (size_t j = 0; j < w.ids.size(); j++) {
                    const int   id = w.ids[j];
                    const float by = centered(facts_[id][0], w.t0);
                    sum[id] += by;
                    for (int k = 0; k < K; k++) probs_[id][k] += (double) w.probs[j * K + k] * by;
                    for (int k = 0; k < kEmb; k++) emb_[id][k] += (double) w.emb[j * kEmb + k] * by;
                    if (by > best[id]) {
                        best[id] = by;
                        std::copy_n(state.begin() + j * D, D, state_.begin() + (size_t) id * D);
                    }
                }
                if (step) step((double) (from + i + 1) / windows_.size());
            }
        }
        for (int i = 0; i < N; i++) {
            probs_.divide(i, std::max(sum[i], 1e-9));
            emb_.unit(i);
        }
    }

    // the clusters of every window, tied to those of the window before by the notes both have
    std::vector<int> tracklets() const {
        const int                     N = (int) facts_.size(), K = (int) names_.size();
        std::vector<std::vector<int>> labels(windows_.size());
        hsvc::parallel_for((int) windows_.size(), [&](int a, int b) {
            for (int i = a; i < b; i++) {
                const Window &      w = windows_[i];
                const int           n = (int) w.ids.size();
                std::vector<float>  p = w.probs;
                std::vector<double> d((size_t) n * n);
                for (int j = 0; j < n; j++) {
                    float *     r  = p.data() + (size_t) j * K;
                    const float by = 1.0f / std::max(std::sqrt(hsvc::dot(r, r, K)), 1e-9f);
                    for (int k = 0; k < K; k++) r[k] *= by;
                }
                for (int j = 0; j < n; j++)
                    for (int k = 0; k < j; k++)
                        d[(size_t) j * n + k] = d[(size_t) k * n + j] =
                            std::max(0.0, 1.0 - hsvc::dot(w.emb.data() + (size_t) j * kEmb, w.emb.data() + (size_t) k * kEmb, kEmb) + lam_ * (1.0 - hsvc::dot(p.data() + (size_t) j * K, p.data() + (size_t) k * K, K)));
                labels[i] = average_linkage(std::move(d), n, tau_);
            }
        });
        std::vector<int>   track(N, -1), owner(N, -1);
        std::vector<float> best(N, -1.0f);
        int                count = 0;
        for (size_t i = 0; i < windows_.size(); i++) {
            const Window &   w = windows_[i];
            const int        own = *std::max_element(labels[i].begin(), labels[i].end()) + 1;
            std::vector<int> name(own, -1), known;
            for (int id : w.ids)
                if (owner[id] >= 0) known.push_back(owner[id]);
            std::sort(known.begin(), known.end());
            known.erase(std::unique(known.begin(), known.end()), known.end());
            if (!known.empty()) {
                const int           cols = (int) known.size();
                std::vector<double> same((size_t) own * cols, 0.0);
                for (size_t j = 0; j < w.ids.size(); j++)
                    if (owner[w.ids[j]] >= 0) same[(size_t) labels[i][j] * cols + (std::lower_bound(known.begin(), known.end(), owner[w.ids[j]]) - known.begin())] += 1;
                const std::vector<int> pairs = best_pairs(same, own, cols);
                for (int l = 0; l < own; l++)
                    if (pairs[l] >= 0 && same[(size_t) l * cols + pairs[l]] > 0) name[l] = known[pairs[l]];
            }
            for (int & l : name)
                if (l < 0) l = count++;
            for (size_t j = 0; j < w.ids.size(); j++) {
                const int   id = w.ids[j];
                const float by = centered(facts_[id][0], w.t0);
                owner[id]      = name[labels[i][j]];
                if (by > best[id]) {
                    best[id]  = by;
                    track[id] = owner[id];
                }
            }
        }
        return track;
    }

    static int renumber(std::vector<int> & label) {
        std::vector<int> all = label;
        std::sort(all.begin(), all.end());
        all.erase(std::unique(all.begin(), all.end()), all.end());
        for (int & l : label) l = (int) (std::lower_bound(all.begin(), all.end(), l) - all.begin());
        return (int) all.size();
    }

    // the sum of the members' rows
    static Rows sums(const Rows & x, const std::vector<int> & label, int count) {
        Rows out(count, x.wide);
        for (int i = 0; i < x.count; i++) out.add(label[i], x[i]);
        return out;
    }

    static std::vector<double> sizes(const std::vector<int> & label, int count) {
        std::vector<double> out(count, 0.0);
        for (int l : label) out[l] += 1;
        return out;
    }

    std::vector<std::pair<int, std::vector<int>>> decode() const {
        const int        N = (int) facts_.size();
        std::vector<int> label = tracklets();
        int              M = renumber(label);
        Rows             unit = probs_;
        for (int i = 0; i < N; i++) unit.unit(i);
        std::vector<double> size = sizes(label, M);
        if (M > 1) {
            Rows e = sums(emb_, label, M), p = sums(unit, label, M);
            for (int i = 0; i < M; i++) {
                e.divide(i, size[i]);
                p.divide(i, size[i]);
            }
            const std::vector<int> to = merge_groups(std::move(e), std::move(p), lam_, size, tau2_);
            for (int & l : label) l = to[l];
            M    = renumber(label);
            size = sizes(label, M);
        }
        for (int turn = 0; turn < refine_; turn++) {
            std::vector<int> big;
            for (int i = 0; i < M; i++)
                if (size[i] >= enough_) big.push_back(i);
            if (big.size() < 2) break;
            Rows e = sums(emb_, label, M), p = sums(probs_, label, M);
            for (int b : big) {
                e.unit(b);
                p.unit(b);
            }
            for (int i = 0; i < N; i++) {
                double most = -1e9;
                for (int b : big) {
                    const double s = emb_.dot(i, e[b]) + lam_ * unit.dot(i, p[b]);
                    if (s > most) {
                        most     = s;
                        label[i] = b;
                    }
                }
            }
            size = sizes(label, M);
        }
        fold(label, size, M);
        absorb(label);

        std::vector<std::pair<int, std::vector<int>>> out;
        std::map<int, std::vector<int>>               members;
        for (int i = 0; i < N; i++) members[label[i]].push_back(i);
        for (auto & [l, ids] : members) {
            const int k    = name(ids);
            auto      have = std::find_if(out.begin(), out.end(), [&](const auto & o) { return o.first == k; });
            if (have == out.end()) out.push_back({ k, ids });
            else have->second.insert(have->second.end(), ids.begin(), ids.end());
        }
        for (auto & o : out) std::sort(o.second.begin(), o.second.end());
        return out;
    }

    // small tracks go to the big one that sounds the most like them
    void fold(std::vector<int> & label, const std::vector<double> & size, int M) const {
        std::vector<int> big;
        for (int i = 0; i < M; i++)
            if (size[i] >= enough_) big.push_back(i);
        if (big.empty()) big.push_back((int) (std::max_element(size.begin(), size.end()) - size.begin()));
        Rows mass = sums(probs_, label, M);
        for (int i = 0; i < M; i++) mass.unit(i);
        std::vector<int> to(M);
        for (int i = 0; i < M; i++) {
            to[i] = i;
            if (std::find(big.begin(), big.end(), i) != big.end()) continue;
            double most = -1e9;
            for (int b : big)
                if (const double s = mass.dot(i, mass[b]); s > most) {
                    most  = s;
                    to[i] = b;
                }
        }
        for (int & l : label) l = to[l];
    }

    // a small track only stays when it clearly is its own instrument, the smaller the clearer
    void absorb(std::vector<int> & label) const {
        const int N = (int) label.size();
        if (share_ <= 0 || absorb_ <= 0) return;
        for (bool again = true; again;) {
            again       = false;
            const int M = renumber(label);
            if (M < 2) return;
            const std::vector<double> size = sizes(label, M);
            Rows                      mean = sums(emb_, label, M);
            for (int i = 0; i < M; i++) mean.divide(i, size[i]);
            std::vector<int> order(M);
            std::iota(order.begin(), order.end(), 0);
            std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return size[a] < size[b]; });
            for (int t : order) {
                const double s = size[t] / N;
                if (s >= share_) break;
                std::vector<int> big;
                double           near = 1e9;
                for (int i = 0; i < M; i++)
                    if (size[i] > size[t]) {
                        big.push_back(i);
                        near = std::min(near, 1.0 - mean.dot(t, mean[i]));
                    }
                if (big.empty() || near >= absorb_ * (1.0 - s / share_)) continue;
                for (int b : big) mean.unit(b);
                for (int i = 0; i < N; i++) {
                    if (label[i] != t) continue;
                    double most = -1e9;
                    int    to   = t;
                    for (int b : big)
                        if (const double v = emb_.dot(i, mean[b]); v > most) {
                            most = v;
                            to   = b;
                        }
                    label[i] = to;
                }
                again = true;
                break;
            }
        }
    }

    int name(const std::vector<int> & ids) const {
        const int           K = (int) names_.size(), D = (int) (state_.size() / facts_.size());
        const double        n = (double) ids.size();
        std::vector<double> x(D + 6, 0.0), sum(K, 0.0);
        double              mean = 0, square = 0, low = 1e9, high = -1e9, all = 0;
        for (int i : ids) {
            const double p = facts_[i][2] / 64.0 - 1.0;
            mean += p / n;
            square += p * p / n;
            low  = std::min(low, p);
            high = std::max(high, p);
            for (int d = 0; d < D; d++) x[d] += state_[(size_t) i * D + d] / n;
            for (int k = 0; k < K; k++) sum[k] += probs_[i][k];
        }
        for (double v : sum) all += v;
        x[D]     = mean;
        x[D + 1] = std::sqrt(std::max(0.0, square - mean * mean));
        x[D + 2] = low;
        x[D + 3] = high;
        x[D + 4] = std::log1p(n) / 5;
        x[D + 5] = chords(ids);
        for (int l = 0; l < 3; l++) {
            const int           wide = (int) x.size(), rows = (int) head_bias_[l].size();
            std::vector<double> y(rows);
            for (int r = 0; r < rows; r++) {
                double s = head_bias_[l][r];
                for (int k = 0; k < wide; k++) s += (double) head_[l][(size_t) r * wide + k] * x[k];
                y[r] = l < 2 ? 0.5 * s * (1 + std::erf(s / std::sqrt(2.0))) : s;
            }
            x = std::move(y);
        }
        auto squash = [&](std::vector<double> & v) {
            const double top = *std::max_element(v.begin(), v.end());
            double       s   = 0;
            for (double & e : v) s += std::exp(e -= top);
            return s;
        };
        const double        low_sum = std::log(squash(x));
        std::vector<double> z(K);
        for (int k = 0; k < K; k++) z[k] = alpha_ * (x[k] - low_sum) + (1 - alpha_) * std::log(std::max(sum[k] / all, 1e-9));
        squash(z);
        int    best = 0;
        double most = -1;
        for (int k = 0; k < K; k++) {
            double s = 0;
            for (int j = 0; j < K; j++) s += credit_[(size_t) k * K + j] * std::exp(z[j]);
            if (s > most) {
                most = s;
                best = k;
            }
        }
        return best;
    }

    // the share of notes that sound together with another one
    double chords(const std::vector<int> & ids) const {
        if (ids.size() > 3000) return 0;
        int many = 0;
        for (int i : ids) {
            int with = 0;
            for (int j : ids) with += std::min(facts_[i][1], facts_[j][1]) > std::max((double) facts_[i][0], (double) facts_[j][0]) + 0.03;
            many += with > 1;
        }
        return (double) many / ids.size();
    }

    void credit(const std::vector<std::string> & families) {
        const size_t K = names_.size();
        credit_.assign(K * K, 0.0);
        for (size_t a = 0; a < K; a++)
            for (size_t b = 0; b < K; b++) {
                const std::string other = " " + families[b] + " ";
                size_t            at    = 0;
                while (at < families[a].size() && a != b) {
                    const size_t end = std::min(families[a].find(' ', at), families[a].size());
                    if (other.find(" " + families[a].substr(at, end - at) + " ") != std::string::npos) credit_[a * K + b] = 0.5;
                    at = end + 1;
                }
                if (a == b) credit_[a * K + b] = 1.0;
            }
    }

    Track track(int k, std::vector<int> ids) const {
        Track t;
        t.name    = names_[k];
        t.program = programs_[k];
        std::stable_sort(ids.begin(), ids.end(), [&](int a, int b) { return facts_[a][2] != facts_[b][2] ? facts_[a][2] < facts_[b][2] : facts_[a][0] < facts_[b][0]; });
        int last = -1;
        for (int i : ids) {
            const Facts & f = facts_[i];
            if (last >= 0 && facts_[last][2] == f[2] && (double) f[0] - facts_[last][0] <= 0.03) continue;
            last = i;
            const double sure = f[3] > 0.5f ? f[5] : f[4];
            t.notes.push_back({ f[0], std::max((double) f[1], f[0] + 0.02), (int) f[2], (int) std::clamp(20 + 107 * sure, 1.0, 127.0) });
        }
        std::stable_sort(t.notes.begin(), t.notes.end(), [](const Hit & a, const Hit & b) { return a.on < b.on; });
        return t;
    }

    const hsvc::Weights &                 w_;
    hsvc::Device &                        dev_;
    Shelf                                 shelf_;
    int                                   layers_ = 0, heads_ = 0, lanes_ = 0, blocks_ = 0, step_ = 0, most_ = 0, below_ = 0, enough_ = 0, refine_ = 0;
    double                                tau_ = 0, tau2_ = 0, lam_ = 0, alpha_ = 0, absorb_ = 0, share_ = 0;
    std::vector<std::string>              names_;
    std::vector<int>                      programs_;
    std::vector<float>                    comb_;
    std::vector<std::unique_ptr<LaneMix>> mixes_;
    std::vector<ggml_tensor *>            bias_;
    std::vector<std::vector<float>>       head_, head_bias_;
    std::vector<double>                   credit_;
    std::vector<Facts>                    facts_;
    std::vector<float>                    inner_, state_;
    std::vector<Window>                   windows_;
    Rows                                  emb_, probs_;
};

}  // namespace runo::midi
