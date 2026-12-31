// drum hits: one model for drum kits, three for orchestral percussion, one of those also says which kind a song needs
#pragma once

#include "notes.h"

#include <functional>
#include <sstream>

namespace runo::midi {

// the part of a gru that goes step by step, song long ones are quicker here than as thousands of tiny card jobs
class Recurrence {
  public:
    Recurrence(const hsvc::Weights & w, const std::string & p) {
        ggml_tensor *            t = w.get(p + ".r");
        const std::vector<float> r = values(t);
        bias_                      = w.floats(p + ".rb");
        H_                         = (int) t->ne[0];
        wide_                      = (H_ + 15) / 16 * 16;
        rows_                      = (3 * H_ + 3) / 4 * 4;
        weights_.assign((size_t) 2 * rows_ * wide_, 0.0f);
        for (int d = 0; d < 2; d++)
            for (int i = 0; i < 3 * H_; i++) std::copy_n(r.begin() + ((size_t) d * 3 * H_ + i) * H_, H_, weights_.begin() + ((size_t) d * rows_ + i) * wide_);
    }

    int size() const { return H_; }

    // x is [6H] a step, forward gates first, out gets [2H] a step
    void run(const float * x, int T, int direction, float * out) const {
        const int          H = H_, pad = wide_;
        const float *      w = weights_.data() + (size_t) direction * rows_ * wide_, *b = bias_.data() + (size_t) direction * H;
        std::vector<float> h(pad, 0.0f), s(rows_), reset(pad), keep(pad), next(pad);
        for (int k = 0; k < T; k++) {
            const int     t = direction ? T - 1 - k : k;
            const float * in = x + ((size_t) t * 2 + direction) * 3 * H;
            hsvc::dots(w, h.data(), rows_, pad, s.data());
            for (int i = 0; i < H; i++) {
                reset[i] = -in[i] - s[i];
                keep[i]  = -in[H + i] - s[H + i];
            }
            squash(reset.data(), H);
            squash(keep.data(), H);
            for (int i = 0; i < H; i++) next[i] = -2 * (in[2 * H + i] + reset[i] * (s[2 * H + i] + b[i]));
            squash(next.data(), H);
            float * o = out + ((size_t) t * 2 + direction) * H;
            for (int i = 0; i < H; i++) {
                const float n = 2 * next[i] - 1;
                o[i] = h[i] = n + keep[i] * (h[i] - n);
            }
        }
    }

  private:
    // 1 / (1 + e^x)
    static void squash(float * x, int n) {
        int i = 0;
#ifdef HSVC_AVX2
        if (hsvc::has_fast_dot()) i = squash8(x, n);
#endif
        for (; i < n; i++) x[i] = 1.0f / (1.0f + std::exp(x[i]));
    }

#ifdef HSVC_AVX2
    HSVC_TARGET static int squash8(float * x, int n) {
        const __m256 one = _mm256_set1_ps(1.0f);
        int          i   = 0;
        for (; i + 8 <= n; i += 8) _mm256_storeu_ps(x + i, _mm256_div_ps(one, _mm256_add_ps(one, exp8(_mm256_loadu_ps(x + i)))));
        return i;
    }
#endif

    int                H_ = 0, wide_ = 0, rows_ = 0;
    std::vector<float> weights_, bias_;
};

class Drummer {
  public:
    static constexpr int kRate44 = 44100;

    Drummer(const hsvc::Weights & w, hsvc::Device & dev) : w_(w), dev_(dev) {
        std::stringstream spec(w.text("dt.d.stem"));
        for (std::string s; std::getline(spec, s, ',');) stem_.push_back(s);
        models_     = w.u32("dt.d.models");
        heads_      = w.u32("dt.d.heads");
        song_heads_ = w.u32("dt.d.song_heads");
        for (int i = 0, n = w.u32("dt.d.towers"); i < n; i++) towers_.push_back(w.ints(("dt.d.tower." + std::to_string(i)).c_str()));
        need_kit_     = w.f32("dt.d.drum_kit");
        need_drum_    = w.f32("dt.d.orchestral_drum");
        need_timpani_ = w.f32("dt.d.timpani");
        need_router_  = w.f32("dt.d.router");
        low_          = Bank(w.floats("bank.drums.low"), 128);
        high_         = Bank(w.floats("bank.drums.high"), 32);
        fine_         = Bank(w.floats("bank.drums.fine"), kFine);
    }

    // mono audio at 44.1 kHz
    std::vector<Hit> run(std::vector<float> audio, const Step & step) {
        std::vector<Hit> out;
        if ((int) audio.size() < kRate44 / 10) return out;
        const std::vector<float> f = look(std::move(audio));
        const int                T = (int) (f.size() / kBands) / 2 * 2;
        if (step) step(0.2);
        std::vector<Said> said;
        said.push_back(orchestral(0, f, T));
        orchestral_ = said[0].router;
        if (step) step(0.6);
        // the three agree closely, a clear no from one of them is enough
        if (said[0].router > 0.05f) {
            for (int i = 1; i < models_; i++) said.push_back(orchestral(i, f, T));
            for (int i = 1; i < models_; i++) {
                orchestral_ += said[i].router;
                add(said[0].drum, said[i].drum);
                add(said[0].timpani, said[i].timpani);
                add(said[0].loud, said[i].loud);
            }
            orchestral_ /= (float) models_;
            for (auto * v : { &said[0].drum, &said[0].timpani, &said[0].loud })
                for (float & x : *v) x /= (float) models_;
        }
        if (orchestral_ < need_router_) {
            Trunk t = trunk("d.kit", f, T);
            chance(t.hits);
            chance(t.loud);
            for (const Peak & p : peaks(t.hits, kDrums, need_kit_)) out.push_back(hit(p, kFirst + p.lane, t.loud[(size_t) p.frame * kDrums + p.lane]));
        } else {
            const Said & s = said[0];
            for (const Peak & p : peaks(s.drum, kDrums, need_drum_)) out.push_back(hit(p, kFirst + p.lane, s.loud[(size_t) p.frame * kDrums + p.lane]));
            const std::vector<Hit> have = out;
            for (const Peak & p : peaks(s.timpani, kTimpani, need_timpani_)) {
                const Hit h = hit(p, kFirstTimpani + p.lane, std::clamp(s.timpani[(size_t) p.frame * kTimpani + p.lane], 0.3f, 1.0f));
                if (std::none_of(have.begin(), have.end(), [&](const Hit & o) { return o.pitch == h.pitch && std::fabs(o.on - h.on) <= 0.04 + 1e-9; })) out.push_back(h);
            }
            std::stable_sort(out.begin(), out.end(), [](const Hit & a, const Hit & b) { return a.on < b.on; });
        }
        if (step) step(1.0);
        return out;
    }

    float orchestral() const { return orchestral_; }

  private:
    static constexpr int kMel = 160, kFine = 120, kBands = kMel + kFine, kDrums = 61, kFirst = 27, kTimpani = 13, kFirstTimpani = 41, kChunk = 8000, kMargin = 200, kOdd = 1411, kRound = 4096;

    struct Peak {
        int frame, lane;
    };

    struct Trunk {
        std::vector<float> state, hits, loud;
    };

    struct Said {
        float              router = 0;
        std::vector<float> drum, timpani, loud;
    };

    static void add(std::vector<float> & a, const std::vector<float> & b) {
        for (size_t i = 0; i < a.size(); i++) a[i] += b[i];
    }

    static void chance(std::vector<float> & v) {
        for (float & x : v) x = 1.0f / (1.0f + std::exp(-x));
    }

    static Hit hit(const Peak & p, int key, float loud) {
        const double on = p.frame / 50.0, v = std::nearbyint(std::clamp((double) loud, 0.05, 1.0) * 1000) / 1000;
        return { on, on + 0.1, key, std::clamp(nearest(v * 127), 1, 127) };
    }

    static std::vector<Peak> peaks(const std::vector<float> & p, int lanes, float need) {
        const int         T = (int) (p.size() / lanes);
        std::vector<int>  last(lanes, -10);
        std::vector<Peak> out;
        for (int t = 0; t < T; t++)
            for (int l = 0; l < lanes; l++) {
                const float v = p[(size_t) t * lanes + l];
                if (v < need || (t > 0 && v < p[(size_t) (t - 1) * lanes + l]) || (t + 1 < T && v < p[(size_t) (t + 1) * lanes + l]) || t - last[l] <= 2) continue;
                last[l] = t;
                out.push_back({ t, l });
            }
        return out;
    }

    // [frames][bands] at 100 a second: mel bands, more of them above 7.8 kHz, narrow ones for the pitch of timpani
    std::vector<float> look(std::vector<float> x) const {
        double square = 0;
        for (float v : x) square += (double) v * v;
        const double gain = std::pow(10.0, -18.0 / 20) / (std::sqrt(square / x.size()) + 1e-9);
        for (float & v : x) v = (float) (v * gain);
        const std::vector<float> y = hsvc::resample(x, kRate44, kRate);
        const int                T = (int) std::min(y.size() / 160, x.size() / 441 + 1);
        std::vector<float>       out((size_t) T * kBands);

        const hsvc::PowerFft     small(512);
        const hsvc::SplitFft     third(2048), round(kRound);
        const std::vector<float> w512 = hsvc::hann(512), w6144 = hsvc::hann(6144), w1411 = hsvc::hann(kOdd);
        const int                fine_bins = fine_.top();
        std::vector<hsvc::Cpx>   once(fine_bins), twice(fine_bins);
        for (int k = 0; k < fine_bins; k++) {
            once[k]  = hsvc::unit_turn(k, 6144);
            twice[k] = hsvc::unit_turn(2 * k, 6144);
        }
        // 1411 is made of odd primes, so its spectrum comes from a convolution with a chirp
        std::vector<hsvc::Cpx> chirp(kOdd);
        std::vector<float>     kernel((size_t) kRound * 4, 0.0f);
        float *                kr = kernel.data(), *ki = kr + kRound, *tr = ki + kRound, *ti = tr + kRound;
        for (int i = 0; i < kOdd; i++) {
            const double a = hsvc::kPi * (double) ((int64_t) i * i % (2 * kOdd)) / kOdd;
            chirp[i]       = { (float) std::cos(a), (float) -std::sin(a) };
            for (int at : { i, (kRound - i) % kRound }) {
                kr[at] = chirp[i].re / kRound;
                ki[at] = -chirp[i].im / kRound;
            }
        }
        round.run(kr, ki, tr, ti);

        hsvc::parallel_for((T + 1) / 2, [&](int p0, int p1) {
            std::vector<float>     in(6144), work, room((size_t) kRound * 4), power(3073);
            std::vector<hsvc::Cpx> sum(kOdd);
            auto                   cut = [&](const std::vector<float> & a, int64_t from, const std::vector<float> & window) {
                const int n = (int) window.size(), lo = (int) std::clamp<int64_t>(-from, 0, n), hi = (int) std::clamp<int64_t>((int64_t) a.size() - from, lo, n);
                std::fill_n(in.begin(), lo, 0.0f);
                for (int k = lo; k < hi; k++) in[k] = a[from + k] * window[k];
                std::fill(in.begin() + hi, in.begin() + n, 0.0f);
            };
            auto finish = [&](const Bank & bank, float * o) {
                bank.apply(power.data(), o);
                log_row(o, 1e-5f, o, bank.count());
            };
            // two real frames share a complex transform, this takes them apart again
            auto apart = [&](const std::vector<hsvc::Cpx> & s, const std::vector<hsvc::Cpx> & mirror, int bins, int side) {
                for (int k = 0; k < bins; k++) {
                    const hsvc::Cpx u = s[k], v = mirror[k];
                    const float     re = side ? u.im + v.im : u.re + v.re, im = side ? v.re - u.re : u.im - v.im;
                    power[k] = 0.25f * (re * re + im * im);
                }
            };
            std::vector<hsvc::Cpx> low(fine_bins), low_mirror(fine_bins), high(kOdd / 2 + 1), high_mirror(kOdd / 2 + 1);
            for (int p = p0; p < p1; p++) {
                const int t[2] = { 2 * p, std::min(2 * p + 1, T - 1) };
                for (int i : t) {
                    cut(y, (int64_t) i * 160 - 256, w512);
                    small.run(in.data(), work, power.data());
                    finish(low_, out.data() + (size_t) i * kBands);
                }

                // only the lowest bins matter here, so three short transforms do and just those get put together
                std::fill(low.begin(), low.end(), hsvc::Cpx{ 0, 0 });
                std::fill(low_mirror.begin(), low_mirror.end(), hsvc::Cpx{ 0, 0 });
                float * parts = room.data() + 4096;
                for (int side = 0; side < 2; side++) {
                    cut(y, (int64_t) t[side] * 160 - 3072, w6144);
                    for (int j = 0; j < 3; j++)
                        for (int k = 0; k < 2048; k++) parts[((size_t) j * 2 + side) * 2048 + k] = in[3 * k + j];
                }
                for (int j = 0; j < 3; j++) {
                    float *ar = parts + (size_t) j * 4096, *ai = ar + 2048, *br = room.data(), *bi = br + 2048;
                    third.run(ar, ai, br, bi);
                    for (int k = 0; k < fine_bins; k++) {
                        const int       m = (2048 - k) % 2048;
                        const hsvc::Cpx w = j == 0 ? hsvc::Cpx{ 1, 0 } : j == 1 ? once[k] : twice[k];
                        low[k]            = low[k] + hsvc::Cpx{ ar[k], ai[k] } * w;
                        low_mirror[k]     = low_mirror[k] + hsvc::Cpx{ ar[m], ai[m] } * hsvc::Cpx{ w.re, -w.im };
                    }
                }
                for (int side = 0; side < 2; side++) {
                    apart(low, low_mirror, fine_bins, side);
                    finish(fine_, out.data() + (size_t) t[side] * kBands + kMel);
                }

                float *ar = room.data(), *ai = ar + kRound, *br = ai + kRound, *bi = br + kRound;
                std::fill_n(ar, 2 * kRound, 0.0f);
                for (int side = 0; side < 2; side++) {
                    cut(x, (int64_t) t[side] * 441 - 705, w1411);
                    for (int k = 0; k < kOdd; k++) {
                        ar[k] += side ? -in[k] * chirp[k].im : in[k] * chirp[k].re;
                        ai[k] += side ? in[k] * chirp[k].re : in[k] * chirp[k].im;
                    }
                }
                round.run(ar, ai, br, bi);
                for (int k = 0; k < kRound; k++) {
                    const float re = ar[k] * kr[k] - ai[k] * ki[k], im = ar[k] * ki[k] + ai[k] * kr[k];
                    ar[k] = re;
                    ai[k] = -im;
                }
                round.run(ar, ai, br, bi);
                for (int k = 0; k < kOdd; k++) sum[k] = hsvc::Cpx{ ar[k], -ai[k] } * chirp[k];
                for (int k = 0; k <= kOdd / 2; k++) {
                    high[k]        = sum[k];
                    high_mirror[k] = sum[(kOdd - k) % kOdd];
                }
                for (int side = 0; side < 2; side++) {
                    apart(high, high_mirror, kOdd / 2 + 1, side);
                    finish(high_, out.data() + (size_t) t[side] * kBands + 128);
                }
            }
        }, 16);
        return out;
    }

    ggml_tensor * per_channel(ggml_context * c, const std::string & name) { return ggml_reshape_3d(c, w_.get(name), 1, 1, ggml_nelements(w_.get(name))); }

    // spectrogram to one vector per 20 ms
    std::vector<float> embed(const std::string & p, const std::vector<float> & f, int T) {
        std::vector<float> out;
        for (int s = 0; s < T; s += kChunk) {
            const int          a = std::max(0, s - kMargin), b = std::min(T, s + kChunk + kMargin), take = (std::min(s + kChunk, T) - s) / 2;
            std::vector<float> in((size_t) (b - a) * kMel);
            for (int t = a; t < b; t++)
                for (int k = 0; k < kMel; k++) in[(size_t) (t - a) * kMel + k] = (f[(size_t) t * kBands + k] + 5.0f) / 3.0f;
            Plan           plan(dev_, 4096);
            Net            n(w_, plan, dev_);
            ggml_context * c     = plan.ctx;
            ggml_tensor *  sound = plan.input(GGML_TYPE_F32, kMel, b - a, 1), * x = sound;
            for (size_t i = 0; i < stem_.size(); i++) {
                const std::string at = p + ".stem." + std::to_string(i);
                if (stem_[i][0] == 'p') {
                    const int t = stem_[i][1] - '0', k = std::stoi(stem_[i].substr(2));
                    x           = ggml_pool_2d(c, x, GGML_OP_POOL_MAX, k, t, k, t, 0, 0);
                } else if (stem_[i][0] == 'c') {
                    x = ggml_silu(c, ggml_add(c, ggml_conv_2d_direct(c, w_.get(at + ".w"), x, 1, 1, 1, 1, 1, 1), per_channel(c, at + ".b")));
                } else {
                    ggml_tensor * y = ggml_silu(c, ggml_add(c, ggml_conv_2d_dw_direct(c, w_.get(at + ".dw.w"), x, 1, 1, 1, 1, 1, 1), per_channel(c, at + ".dw.b")));
                    x               = ggml_add(c, x, ggml_add(c, ggml_conv_2d_direct(c, w_.get(at + ".pw.w"), y, 1, 1, 0, 0, 1, 1), per_channel(c, at + ".pw.b")));
                }
            }
            const int64_t F = x->ne[0], N = x->ne[1];
            x               = ggml_cont(c, ggml_permute(c, x, 2, 1, 0, 3));
            ggml_tensor * in_gates = n.linear(p + ".bands", n.flat(x));
            ggml_tensor * y        = n.gru(p + ".bands", ggml_reshape_3d(c, in_gates, in_gates->ne[0], N, F));
            const int64_t H        = y->ne[0] / 2;
            ggml_tensor * ahead    = ggml_view_2d(c, y, H, N, y->nb[1], (F - 1) * y->nb[2]), * behind = ggml_view_2d(c, y, H, N, y->nb[1], H * y->nb[0]);
            ggml_tensor * mean     = ggml_mean(c, ggml_cont(c, ggml_permute(c, y, 1, 2, 0, 3)));
            x                      = ggml_concat(c, ggml_concat(c, ahead, behind, 0), ggml_reshape_2d(c, mean, 2 * H, N), 0);
            x                      = n.linear(p + ".bands.out", x);
            x                      = plan.output(ggml_cont(c, ggml_view_2d(c, x, x->ne[0], take, x->nb[1], (s - a) / 2 * x->nb[1])));
            plan.ready();
            send(sound, in.data());
            plan.run();
            const std::vector<float> part = hsvc::Graph::read(x);
            out.insert(out.end(), part.begin(), part.end());
        }
        return out;
    }

    const Recurrence & recurrence(const std::string & p) {
        auto & r = known_[p];
        if (!r) r = std::make_unique<Recurrence>(w_, p);
        return *r;
    }

    // several grus over the same frames, both directions of each at once
    std::vector<std::vector<float>> recur(const std::vector<std::string> & names, const std::vector<std::vector<float>> & in, int T) {
        std::vector<const Recurrence *> r;
        std::vector<std::vector<float>> out;
        for (const std::string & p : names) {
            r.push_back(&recurrence(p));
            out.emplace_back((size_t) T * 2 * r.back()->size());
        }
        hsvc::parallel_for((int) names.size() * 2, [&](int a, int b) {
            for (int i = a; i < b; i++) r[i / 2]->run(in[i / 2].data(), T, i % 2, out[i / 2].data());
        });
        return out;
    }

    // every frame looks at the whole song, there are no positions, short heads get zeros so the fast attention takes them
    ggml_tensor * across(Net & n, ggml_tensor * qkv, int heads) {
        const int64_t size = qkv->ne[0] / 3 / heads, T = qkv->ne[1], wide = std::max<int64_t>(64, size);
        qkv                = ggml_reshape_3d(n.c, qkv, qkv->ne[0], T, 1);
        auto part          = [&](int i) {
            ggml_tensor * t = ggml_cont(n.c, ggml_permute(n.c, n.third(qkv, i, heads), 0, 2, 1, 3));
            return size < wide ? ggml_pad(n.c, t, (int) (wide - size), 0, 0, 0) : t;
        };
        ggml_tensor * o = ggml_flash_attn_ext(n.c, part(0), ggml_cast(n.c, part(1), GGML_TYPE_F16), ggml_cast(n.c, part(2), GGML_TYPE_F16), nullptr, 1.0f / std::sqrt((float) size), 0.0f, 0.0f);
        return ggml_reshape_2d(n.c, ggml_cont(n.c, ggml_view_3d(n.c, o, size, heads, T, o->nb[1], o->nb[2], 0)), size * heads, T);
    }

    Trunk trunk(const std::string & p, const std::vector<float> & f, int all) {
        std::vector<float> x = embed(p, f, all), gates;
        const int64_t      W = w_.get(p + ".bands.out.b")->ne[0], T = (int64_t) x.size() / W;
        {
            hsvc::Graph    g(dev_);
            Net            n(w_, g);
            ggml_context * c = g.ctx;
            ggml_tensor *  h = g.input(x.data(), GGML_TYPE_F32, W, T);
            ggml_tensor *  y = ggml_reshape_3d(c, ggml_cont(c, ggml_transpose(c, h)), 1, T, W);
            y                = ggml_conv_2d_dw_direct(c, w_.get(p + ".time.dw.w"), y, 1, 1, 0, 7, 1, 1);
            y                = ggml_cont(c, ggml_transpose(c, ggml_reshape_2d(c, y, T, W)));
            h                = ggml_add(c, h, n.linear(p + ".time.pw", ggml_silu(c, ggml_add(c, y, w_.get(p + ".time.dw.b")))));
            ggml_tensor * in = n.linear(p + ".gru", n.norm(p + ".gru.ln", h));
            g.run({ h, in });
            gates = hsvc::Graph::read(in);
            x     = hsvc::Graph::read(h);
        }
        const std::vector<float>        y = recur({ p + ".gru" }, { gates }, (int) T)[0];
        std::vector<std::string>        names;
        std::vector<std::vector<float>> tower(towers_.size());
        Trunk                           out;
        {
            hsvc::Graph                g(dev_);
            Net                        n(w_, g);
            ggml_context *             c = g.ctx;
            ggml_tensor *              h = ggml_add(c, g.input(x.data(), GGML_TYPE_F32, W, T), n.linear(p + ".gru.out", g.input(y.data(), GGML_TYPE_F32, (int64_t) y.size() / T, T)));
            h                            = ggml_add(c, h, n.linear(p + ".attn.out", across(n, n.linear(p + ".attn.qkv", n.norm(p + ".attn.ln", h)), song_heads_)));
            std::vector<ggml_tensor *> outs = { h, n.linear(p + ".rest", h), n.linear(p + ".vel", h) };
            for (size_t i = 0; i < towers_.size(); i++) {
                names.push_back(p + ".tower." + std::to_string(i));
                outs.push_back(n.linear(names.back(), h));
            }
            g.run(outs);
            hsvc::Graph::read(outs[0], out.state);
            hsvc::Graph::read(outs[1], out.hits);
            hsvc::Graph::read(outs[2], out.loud);
            for (size_t i = 0; i < towers_.size(); i++) hsvc::Graph::read(outs[3 + i], tower[i]);
        }
        // each family of drums has a tower that only speaks for its own keys
        const std::vector<std::vector<float>> says = recur(names, tower, (int) T);
        for (size_t i = 0; i < towers_.size(); i++) {
            const std::vector<float> m = values(w_.get(names[i] + ".out.w")), b = values(w_.get(names[i] + ".out.b"));
            const int                S = (int) (says[i].size() / T), wide = S + (int) W;
            for (int64_t t = 0; t < T; t++)
                for (size_t k = 0; k < towers_[i].size(); k++) {
                    const float * r = m.data() + k * wide;
                    out.hits[t * kDrums + towers_[i][k]] = b[k] + hsvc::dot(r, says[i].data() + t * S, S) + hsvc::dot(r + S, out.state.data() + t * W, (int) W);
                }
        }
        return out;
    }

    // the narrow bands, the group norms are over the whole song so their numbers get collected first
    std::vector<float> pitched(const std::string & p, const std::vector<float> & f, int T) {
        double sum = 0;
        float  low = 1e9f;
        for (int t = 0; t < T; t++)
            for (int k = kMel; k < kBands; k++) {
                sum += f[(size_t) t * kBands + k];
                low = std::min(low, f[(size_t) t * kBands + k]);
            }
        const float mean = (float) (sum / ((double) T * kFine));
        low              = (low - mean) / 4.0f;
        std::vector<std::vector<float>> scale, shift;
        std::vector<float>              out;
        for (int pass = 0; pass <= 3; pass++) {
            const int64_t       C = pass < 3 ? w_.get(p + ".cq." + std::to_string(pass) + ".b")->ne[0] : 0;
            std::vector<double> sums(4, 0.0), squares(4, 0.0);
            double              count = 0;
            for (int s = 0; s < T; s += kChunk) {
                const int          a = std::max(0, s - 16), b = std::min(T, s + kChunk + 16), size = std::min(s + kChunk, T) - s, half = pass ? 2 : 1;
                std::vector<float> in((size_t) (b - a) * kFine * 3);
                for (int t = a; t < b; t++)
                    for (int c = 0; c < 3; c++)
                        for (int k = 0; k < kFine; k++) {
                            const int from = k + (c == 0 ? 0 : c == 1 ? 14 : 24);
                            in[((size_t) c * (b - a) + (t - a)) * kFine + k] = from < kFine ? (f[(size_t) t * kBands + kMel + from] - mean) / 4.0f : low;
                        }
                hsvc::Graph    g(dev_);
                Net            n(w_, g);
                ggml_context * c = g.ctx;
                ggml_tensor *  x = g.input(in.data(), GGML_TYPE_F32, kFine, b - a, 3);
                for (int i = 0; i < 3 && i <= pass; i++) {
                    const std::string at = p + ".cq." + std::to_string(i);
                    ggml_tensor *     y  = ggml_conv_2d_direct(c, w_.get(at + ".w"), x, 1, i == 1 ? 2 : 1, i ? 2 : 3, i ? 1 : 2, 1, 1);
                    y                    = ggml_add(c, y, per_channel(c, at + ".b"));
                    if (i < pass) {
                        const int64_t K = (int64_t) scale[i].size();
                        y = ggml_silu(c, ggml_add(c, ggml_mul(c, y, g.input(scale[i].data(), GGML_TYPE_F32, 1, 1, K)), g.input(shift[i].data(), GGML_TYPE_F32, 1, 1, K)));
                        if (i == 2) y = ggml_add(c, y, x);
                    }
                    x = y;
                }
                x = ggml_view_3d(c, x, kFine, size / half, x->ne[2], x->nb[1], x->nb[2], (s - a) / half * x->nb[1]);
                if (pass == 3) {
                    x = ggml_cont(c, ggml_permute(c, x, 0, 2, 1, 3));
                    x = ggml_silu(c, n.linear(p + ".cq.out", ggml_reshape_2d(c, x, x->ne[0] * x->ne[1], x->ne[2])));
                    g.run({ x });
                    const std::vector<float> part = hsvc::Graph::read(x);
                    out.insert(out.end(), part.begin(), part.end());
                    continue;
                }
                x                 = ggml_cont(c, x);
                ggml_tensor * one = ggml_mean(c, x), * two = ggml_mean(c, ggml_sqr(c, x));
                g.run({ one, two });
                const std::vector<float> m = hsvc::Graph::read(one), q = hsvc::Graph::read(two);
                for (size_t i = 0; i < m.size(); i++) {
                    const size_t group = i / (m.size() / 4);
                    sums[group] += m[i];
                    squares[group] += q[i];
                }
                count += (double) m.size() / 4;
            }
            if (pass == 3) break;
            const std::vector<float> w = w_.floats(p + ".cq." + std::to_string(pass) + ".norm.w"), b = w_.floats(p + ".cq." + std::to_string(pass) + ".norm.b");
            scale.emplace_back(C);
            shift.emplace_back(C);
            for (int64_t k = 0; k < C; k++) {
                const int64_t g = k / (C / 4);
                const double  m = sums[g] / count, by = 1.0 / std::sqrt(std::max(0.0, squares[g] / count - m * m) + 1e-5);
                scale.back()[k] = (float) (w[k] * by);
                shift.back()[k] = (float) (b[k] - m * by * w[k]);
            }
        }
        return out;
    }

    Said orchestral(int which, const std::vector<float> & f, int all) {
        const std::string  p = "d.orch." + std::to_string(which);
        Trunk              t = trunk(p + ".base", f, all);
        std::vector<float> fine = pitched(p, f, all), sure = t.hits, gates;
        const int64_t      T = (int64_t) t.hits.size() / kDrums;
        chance(sure);
        auto in = [&](hsvc::Graph & g, const std::vector<float> & v) { return g.input(v.data(), GGML_TYPE_F32, (int64_t) v.size() / T, T); };
        {
            hsvc::Graph   g(dev_);
            Net           n(w_, g);
            ggml_tensor * x = ggml_concat(g.ctx, ggml_concat(g.ctx, in(g, t.state), in(g, fine), 0), in(g, sure), 0);
            x               = n.linear(p + ".gru.0", ggml_silu(g.ctx, n.linear(p + ".in", x)));
            g.run({ x });
            gates = hsvc::Graph::read(x);
        }
        std::vector<float> y = recur({ p + ".gru.0" }, { gates }, (int) T)[0];
        {
            hsvc::Graph   g(dev_);
            Net           n(w_, g);
            ggml_tensor * x = n.linear(p + ".gru.1", in(g, y));
            g.run({ x });
            gates = hsvc::Graph::read(x);
        }
        y = recur({ p + ".gru.1" }, { gates }, (int) T)[0];
        Said                       s;
        hsvc::Graph                g(dev_);
        Net                        n(w_, g);
        ggml_context *             c = g.ctx;
        ggml_tensor *              r = in(g, y);
        r                            = n.norm(p + ".ln", ggml_add(c, r, n.linear(p + ".attn", across(n, n.linear(p + ".qkv", r), heads_))));
        ggml_tensor *              m = ggml_reshape_2d(c, ggml_mean(c, ggml_cont(c, ggml_transpose(c, r))), r->ne[0], 1);
        std::vector<ggml_tensor *> outs = { n.linear(p + ".gate.1", ggml_silu(c, n.linear(p + ".gate.0", m))), n.linear(p + ".delta", r), n.linear(p + ".timpani", r) };
        g.run(outs);
        std::vector<float> gate = hsvc::Graph::read(outs[0]);
        chance(gate);
        s.router = gate[0];
        s.drum   = hsvc::Graph::read(outs[1]);
        add(s.drum, t.hits);
        chance(s.drum);
        s.timpani = hsvc::Graph::read(outs[2]);
        chance(s.timpani);
        s.loud = std::move(t.loud);
        chance(s.loud);
        return s;
    }

    const hsvc::Weights &                              w_;
    hsvc::Device &                                     dev_;
    std::vector<std::string>                           stem_;
    std::vector<std::vector<int>>                      towers_;
    int                                                models_ = 0, heads_ = 0, song_heads_ = 0;
    float                                              need_kit_ = 0, need_drum_ = 0, need_timpani_ = 0, need_router_ = 0, orchestral_ = 0;
    Bank                                               low_, high_, fine_;
    std::map<std::string, std::unique_ptr<Recurrence>> known_;
};

}  // namespace runo::midi
