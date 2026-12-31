// a second look at every note with what the listener thought about it: drops wrong ones, moves edges, adds missing ones
#pragma once

#include "notes.h"

#include <map>

namespace runo::midi {

inline double four_digits(double v) { return std::nearbyint(v * 1e4) / 1e4; }

inline std::vector<float> spaced(double lo, double hi, int n) {
    std::vector<float> out(n);
    for (int i = 0; i < n; i++) out[i] = (float) std::exp(std::log(lo) + (std::log(hi) - std::log(lo)) * i / (n - 1));
    return out;
}

class Repairer {
  public:
    Repairer(const hsvc::Weights & w, hsvc::Device & dev) : w_(w), dev_(dev) {
        layers_ = w.u32("dt.e.layers");
        heads_  = w.u32("dt.e.heads");
        keep_   = w.f32("dt.e.keep");
        insert_ = w.f32("dt.e.insert");
        for (int i = 0; i < kLengths; i++) length_[i] = (float) std::exp(std::log(0.01) + (std::log(16.0) - std::log(0.01)) * (i + 0.5) / kLengths);
    }

    std::vector<Note> run(const Impression & heard, const std::vector<Note> & found, const Step & step) {
        std::vector<In> in;
        for (size_t i = 0; i < found.size(); i++) {
            const Note & n  = found[i];
            const double on = four_digits(n.start);
            const int    v  = (int) std::clamp(std::nearbyint(1 + 126 * ((double) n.sure - 0.25) / 0.75), 1.0, 127.0);
            in.push_back({ (float) on, (float) std::max(four_digits(n.end), on + 1e-3), n.pitch, v, (int) i });
        }
        std::stable_sort(in.begin(), in.end(), [](const In & a, const In & b) { return a.on != b.on ? a.on < b.on : a.pitch < b.pitch; });
        const std::vector<float> proof = evidence(heard, found);
        std::vector<Out>         kept, added;
        double                   end = 0;
        for (const In & n : in) end = std::max(end, (double) n.off);
        // a peak on the very first frame can land just before 0 where no window looks
        for (const In & n : in)
            if (n.on < 0) kept.push_back({ n.on, n.off, n.pitch, 1.0f, false });
        for (double t0 = 0; t0 < end + kWindow && !in.empty(); t0 += kWindow) {
            const auto at = [&](double t) { return (size_t) (std::lower_bound(in.begin(), in.end(), t, [](const In & n, double v) { return (double) n.on < v; }) - in.begin()); };
            const size_t lo = at(t0), hi = at(t0 + kWindow);
            if (hi <= lo) continue;
            if (hi - lo > 4096) {
                for (size_t i = lo; i < hi; i++) kept.push_back({ in[i].on, in[i].off, in[i].pitch, 1.0f, false });
                continue;
            }
            window({ in.begin() + lo, in.begin() + hi }, proof, t0, kept, added);
            if (step) step(std::min(1.0, (t0 + kWindow) / end));
        }
        return join(kept, added);
    }

  private:
    static constexpr double kWindow  = 8.0;
    static constexpr int    kLengths = 128, kMoves = 201, kRatios = 161, kPlaces = 401, kPitches = 49, kProof = 33 + 2 * kChannels, kNear = 110;

    struct In {
        float on, off;
        int   pitch, vel, from;
    };

    struct Out {
        double on, off;
        int    pitch;
        float  score;
        bool   added;
    };

    std::vector<float> evidence(const Impression & m, const std::vector<Note> & notes) const {
        const int          N = (int) notes.size(), T = m.frames;
        std::vector<Heard> first, all;
        for (const Note & n : notes) {
            const int a = std::clamp(nearest(n.start / kFrame), 0, T - 1), b = std::clamp(nearest(n.end / kFrame), a + 1, std::max(T, a + 1));
            first.push_back({ a, a + 1, n.pitch - kLowest });
            all.push_back({ a, b, n.pitch - kLowest });
        }
        const std::vector<float> at = m.last->means(first), mean = m.last->means(all);
        std::vector<float>       out((size_t) N * kProof);
        hsvc::parallel_for(N, [&](int n0, int n1) {
            for (int i = n0; i < n1; i++) {
                const int  A = all[i].start, B = all[i].end, L = all[i].key, own = notes[i].voice * 3, other = 3 - own, span = std::max(B - A, 1);
                float *    f   = out.data() + (size_t) i * kProof;
                auto       see = [&](int map, int t, int l) { return m.at(map, std::clamp(t, 0, T - 1), l); };
                for (int d = -2; d <= 2; d++) *f++ = see(own, A + d, L);
                for (int j = 0; j < 8; j++) *f++ = see(own + 1, A + j * span / 8, L);
                for (int k : { 1, 3, 6, 12 }) *f++ = see(own + 1, B - 1 + k, L);
                float before = 0;
                for (int k = 1; k <= 5; k++)
                    if (A - k >= 0) before = std::max(before, m.at(own + 1, A - k, L));
                *f++        = before;
                float top   = 0, where = 0;
                int   best  = -1;
                for (int t = A + 1; t < std::min(B + 12, T); t++)
                    if (best < 0 || m.at(own + 2, t, L) > top) {
                        top  = m.at(own + 2, t, L);
                        best = t - A - 1;
                    }
                if (best >= 0) where = (float) std::min((best + 1.0) / span, 2.0);
                *f++ = top;
                *f++ = where;
                *f++ = see(own + 2, B - 1, L);
                *f++ = std::max({ see(other, A - 1, L), see(other, A, L), see(other, A + 1, L) });
                *f++ = see(other + 1, A, L);
                float sum = 0;
                for (int j = 0; j < 4; j++) sum += see(other + 1, A + j * span / 4, L);
                *f++ = sum / 4;
                *f++ = own ? 1.0f : 0.0f;
                for (int d : { -1, 1, -12, 12, 19, 24 }) *f++ = L + d < 0 || L + d >= kKeys ? 0.0f : std::max({ see(kOnset, A - 1, L + d), see(kOnset, A, L + d), see(kOnset, A + 1, L + d) });
                f[0] = settle(at.data() + (size_t) i * kChannels, f + 2);
                f[1] = settle(mean.data() + (size_t) i * kChannels, f + 2 + kChannels);
            }
        }, 32);
        return out;
    }

    // evened out in steps of a 32nd, gives the log of how far it spread
    static float settle(const float * x, float * out) {
        double sum = 0, square = 0;
        for (int c = 0; c < kChannels; c++) sum += x[c];
        const double mean = sum / kChannels;
        for (int c = 0; c < kChannels; c++) square += (x[c] - mean) * (x[c] - mean);
        const float spread = (float) std::sqrt(square / kChannels) + 1e-6f;
        for (int c = 0; c < kChannels; c++) out[c] = std::nearbyint(std::clamp((x[c] - (float) mean) / spread, -3.96f, 3.96f) * 32.0f) / 32.0f;
        return std::log(spread);
    }

    static void waves(float x, const std::vector<float> & lengths, float * out) {
        const size_t n = lengths.size();
        for (size_t i = 0; i < n; i++) {
            const float a = (float) (2 * hsvc::kPi) * x / lengths[i];
            out[i]        = std::sin(a);
            out[n + i]    = std::cos(a);
        }
    }

    // where a note sits between its neighbours and on the beat the window seems to have
    std::vector<float> surroundings(const std::vector<In> & k, const std::vector<float> & on, const std::vector<float> & dur) const {
        static const std::vector<float> clock = spaced(0.01, 32.0, 12), sizes = spaced(0.04, 40.0, 12), beats = spaced(0.18, 1.5, 72);
        const int                       N = (int) k.size();
        std::vector<float>              out((size_t) N * kNear);
        auto                            squeeze = [](float x) { return std::copysign(std::log1p(std::fabs(x) * 20), x); };
        std::vector<float>              strength(beats.size()), phase(beats.size());
        for (size_t p = 0; p < beats.size(); p++) {
            double re = 0, im = 0;
            for (float t : on) {
                const float a = (float) (2 * hsvc::kPi) * t / beats[p];
                re += std::cos(a);
                im += std::sin(a);
            }
            strength[p] = (float) (std::sqrt(re * re + im * im) / std::max(1, N));
            phase[p]    = (float) std::atan2(im, re);
        }
        int   pick[2];
        auto  left = strength;
        for (int & best : pick) {
            best = (int) (std::max_element(left.begin(), left.end()) - left.begin());
            for (int p = std::max(0, best - 3); p <= std::min((int) left.size() - 1, best + 3); p++) left[p] = -1;
        }
        hsvc::parallel_for(N, [&](int n0, int n1) {
            for (int i = n0; i < n1; i++) {
                float *     f = out.data() + (size_t) i * kNear;
                const float size = std::log(std::max(dur[i], 1e-4f)), off = on[i] + dur[i];
                waves(on[i], clock, f);
                waves(size, sizes, f + 24);
                waves(off, clock, f + 48);
                f[72] = (size + 3) / 3;
                f[73] = std::min(dur[i], 8.0f) / 2;
                float before = 10, after = 10, before_off = 0;
                int   chord = 0, dense = 0, same = 0;
                for (int j = 0; j < N; j++) {
                    const float dt = on[j] - on[i], far = std::fabs(dt);
                    chord += far < 0.035f;
                    dense += far < 0.5f;
                    if (j == i || k[j].pitch != k[i].pitch) continue;
                    same += far < 0.25f;
                    if (dt <= 0 && -dt < before) {
                        before     = -dt;
                        before_off = on[j] + dur[j];
                    }
                    if (dt > 0 && dt < after) after = dt;
                }
                float * c = f + 74;
                c[0]      = squeeze(before);
                c[1]      = squeeze(before < 10 ? on[i] - before_off : 10.0f);
                c[2]      = squeeze(after);
                c[3]      = squeeze(after < 10 ? off - (on[i] + after) : -10.0f);
                c[4]      = std::log1p((float) chord);
                c[5] = c[6] = std::log1p((float) dense);
                c[7]        = std::log1p((float) same);
                c += 8;
                for (int p : pick) {
                    const float base = (float) (2 * hsvc::kPi) * on[i] / beats[p] - phase[p];
                    for (int m : { 1, 2, 3, 4, 6, 8 }) {
                        *c++ = std::sin(m * base);
                        *c++ = std::cos(m * base);
                    }
                    *c++ = strength[p];
                    *c++ = std::log(beats[p]);
                }
            }
        }, 32);
        return out;
    }

    static int best_box(const float * logits, int n, int half) {
        std::vector<double> sum(n + 1, 0.0);
        const float         top = *std::max_element(logits, logits + n);
        for (int i = 0; i < n; i++) sum[i + 1] = sum[i] + std::exp(logits[i] - top);
        int    best = 0;
        double most = -1;
        for (int i = 0; i < n; i++) {
            const double s = sum[std::min(n, i + half + 1)] - sum[std::max(0, i - half)];
            // sums of the same bins can differ in the last digits, the first one counts
            if (s > most * (1 + 1e-9)) {
                most = s;
                best = i;
            }
        }
        return best;
    }

    void window(const std::vector<In> & k, const std::vector<float> & proof, double t0, std::vector<Out> & kept, std::vector<Out> & added) {
        const int            N = (int) k.size();
        std::vector<float>   on(N), dur(N), ev((size_t) N * kProof);
        std::vector<int32_t> none(N, 0), pitch(N), vel(N);
        for (int i = 0; i < N; i++) {
            on[i]    = (float) (k[i].on - t0);
            dur[i]   = std::max(k[i].off - k[i].on, 0.0f);
            pitch[i] = k[i].pitch;
            vel[i]   = k[i].vel / 8;
            std::copy_n(proof.begin() + (size_t) k[i].from * kProof, kProof, ev.begin() + (size_t) i * kProof);
        }
        const std::vector<float>        near = surroundings(k, on, dur);
        static const std::vector<float> clock = spaced(0.02, 40.0, 10), steps = spaced(2.0, 96.0, 4);
        std::vector<float>              cosines((size_t) N * 14), sines(cosines.size());
        for (int i = 0; i < N; i++)
            for (int j = 0; j < 14; j++) {
                const float a = (j < 10 ? on[i] : (float) pitch[i]) * ((float) (2 * hsvc::kPi) / (j < 10 ? clock[j] : steps[j - 10]));
                cosines[(size_t) i * 14 + j] = std::cos(a);
                sines[(size_t) i * 14 + j]   = std::sin(a);
            }

        hsvc::Graph    g(dev_);
        Net            n(w_, g);
        ggml_context * c = g.ctx;
        ggml_tensor *  x = ggml_get_rows(c, w_.get("e.pitch"), g.input(pitch.data(), GGML_TYPE_I32, N));
        x                = ggml_add(c, x, ggml_get_rows(c, w_.get("e.vel"), g.input(vel.data(), GGML_TYPE_I32, N)));
        x                = ggml_add(c, x, ggml_get_rows(c, w_.get("e.inst"), g.input(none.data(), GGML_TYPE_I32, N)));
        x                = ggml_add(c, x, n.linear("e.near.1", ggml_silu(c, n.linear("e.near.0", g.input(near.data(), GGML_TYPE_F32, kNear, N)))));
        x                = ggml_add(c, x, n.linear("e.heard.1", ggml_silu(c, n.linear("e.heard.0", g.input(ev.data(), GGML_TYPE_F32, kProof, N)))));
        x                = n.rms("e.norm_in", x);
        const int64_t D = x->ne[0], head = D / heads_;
        ggml_tensor * cs = g.input(cosines.data(), GGML_TYPE_F32, 14, 1, N), * sn = g.input(sines.data(), GGML_TYPE_F32, 14, 1, N);
        for (int l = 0; l < layers_; l++) {
            const std::string p  = "e." + std::to_string(l);
            ggml_tensor *     h  = n.rms(p + ".n1", x);
            ggml_tensor *     q  = ggml_reshape_3d(c, n.linear(p + ".q", h), head, heads_, N);
            ggml_tensor *     kv = n.linear(p + ".kv", h);
            ggml_tensor *     ky = ggml_view_3d(c, kv, head, heads_, N, head * kv->nb[0], kv->nb[1], 0);
            ggml_tensor *     v  = ggml_view_3d(c, kv, head, heads_, N, head * kv->nb[0], kv->nb[1], D * kv->nb[0]);
            ggml_tensor *     o  = n.attend(n.turn(q, cs, sn), n.turn(ky, cs, sn), v, nullptr, 1.0f / std::sqrt((float) head), false);
            x                    = ggml_add(c, x, n.linear(p + ".out", n.flat(o)));
            ggml_tensor * u      = n.linear(p + ".up", n.rms(p + ".n2", x));
            const int64_t wide   = u->ne[0] / 2;
            u                    = ggml_mul(c, ggml_silu(c, ggml_cont(c, ggml_view_2d(c, u, wide, N, u->nb[1], 0))), ggml_view_2d(c, u, wide, N, u->nb[1], wide * u->nb[0]));
            x                    = ggml_add(c, x, n.linear(p + ".down", u));
        }
        x = n.rms("e.norm_out", x);
        std::vector<ggml_tensor *> outs = { n.linear("e.keep", x), n.linear("e.onset", x), n.linear("e.length", x), n.linear("e.new.0", x), n.linear("e.new.1", x) };
        g.run(outs);
        const std::vector<float> keep = hsvc::Graph::read(outs[0]), move = hsvc::Graph::read(outs[1]), ratio = hsvc::Graph::read(outs[2]), extra[2] = { hsvc::Graph::read(outs[3]), hsvc::Graph::read(outs[4]) };
        const size_t             wide = (size_t) outs[3]->ne[0];
        auto                     chance = [](float v) { return 1.0f / (1.0f + std::exp(-v)); };
        for (int i = 0; i < N; i++) {
            const float start = on[i] + (float) (best_box(move.data() + (size_t) i * kMoves, kMoves, 10) * 0.005 - 0.5);
            const float long_ = std::max(dur[i], 1e-4f) * std::exp((float) (best_box(ratio.data() + (size_t) i * kRatios, kRatios, 3) * 0.05 - 4.0));
            const float p     = chance(keep[i]);
            if (start >= 0 && start < kWindow && p >= keep_) kept.push_back({ start + t0, (double) (start + long_) + t0, k[i].pitch, p, false });
            for (const auto & e : extra) {
                const float * z     = e.data() + (size_t) i * wide;
                const float   score = chance(z[0]);
                if (score < insert_) continue;
                const int   moved = (int) (std::max_element(z + 1, z + 1 + kPitches) - (z + 1)) - kPitches / 2;
                const float at    = on[i] + (float) (best_box(z + 1 + kPitches, kPlaces, 5) * 0.01 - 1.0);
                if (at >= 0 && at < kWindow) added.push_back({ at + t0, (double) (at + likely_length(z + 1 + kPitches + kPlaces)) + t0, std::clamp(k[i].pitch + moved, 0, 127), score, true });
            }
        }
    }

    float likely_length(const float * z) const {
        const float top = *std::max_element(z, z + kLengths);
        int         best = 0;
        double      most = -1;
        for (int b = 0; b < kLengths; b++) {
            double s = 0;
            for (int a = 0; a < kLengths; a++)
                if (std::fabs(length_[b] - length_[a]) <= std::max(0.2f * length_[a], 0.05f)) s += std::exp(z[a] - top);
            if (s > most * (1 + 1e-9)) {
                most = s;
                best = b;
            }
        }
        return length_[best];
    }

    // a kept note never goes away for an added one, added ones that repeat each other lose the less likely
    std::vector<Note> join(const std::vector<Out> & kept, std::vector<Out> added) const {
        std::map<int, std::vector<double>> taken;
        for (const Out & o : kept) taken[o.pitch].push_back(o.on);
        added.erase(std::remove_if(added.begin(), added.end(), [&](const Out & o) {
            for (double t : taken[o.pitch])
                if (std::fabs(t - o.on) < 0.03) return true;
            return false;
        }), added.end());
        std::stable_sort(added.begin(), added.end(), [](const Out & a, const Out & b) { return a.pitch != b.pitch ? a.pitch < b.pitch : a.on < b.on; });
        std::vector<bool> keep(added.size(), true);
        for (size_t i = 0; i + 1 < added.size(); i++) {
            if (added[i].pitch != added[i + 1].pitch || added[i + 1].on - added[i].on >= 0.03 || !keep[i]) continue;
            keep[added[i].score >= added[i + 1].score ? i + 1 : i] = false;
        }
        std::vector<Note> out;
        auto              write = [&](const Out & o) {
            const double on = four_digits(o.on);
            out.push_back({ on, four_digits(std::max(o.off, o.on + 0.01)), o.pitch, o.score, o.added ? 1 : 0 });
        };
        for (const Out & o : kept) write(o);
        for (size_t i = 0; i < added.size(); i++)
            if (keep[i]) write(added[i]);
        return out;
    }

    const hsvc::Weights & w_;
    hsvc::Device &        dev_;
    int                   layers_ = 0, heads_ = 0;
    float                 keep_ = 0, insert_ = 0, length_[kLengths];
};

}  // namespace runo::midi
