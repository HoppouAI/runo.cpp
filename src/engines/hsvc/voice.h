// one trained singer: 100 Hz content and controls in, 48 kHz audio out
#pragma once

#include "controls.h"
#include "net.h"

#include <cmath>

namespace hsvc {

struct Voice {
    static constexpr int kContent = 768, kHop = 480, kBins = 1025, kErb = 256, kSpec = 128, kOut = 15;

    Weights                  w;
    std::string              name;
    std::vector<std::string> speakers;
    int                      hidden, enc, dec, spec;
    float                    quiet, slope, top_hz;
    Stft                     stft{ 2048, 240, 960 };

    // fresh pages for these cost more time than the maths, so every chunk reuses them, one conversion at a time
    mutable struct Scratch {
        std::vector<Cpx>   z[5];
        std::vector<float> seen, hr, hi, nr, ni, re, im;
    } room;

    Voice(const std::string & path, Device & dev)
        : w(path, "hsvc-voice", &dev), name(w.text("hsvc.name")), speakers(w.texts("hsvc.speakers")), hidden(w.u32("hsvc.hidden")), enc(w.u32("hsvc.enc_layers")),
          dec(w.u32("hsvc.dec_layers")), spec(w.u32("hsvc.spec_layers")), quiet(w.f32("hsvc.silence_thresh")), slope(w.f32("hsvc.silence_slope")), top_hz(w.f32("hsvc.top_hz")) {}

    bool indexed() const { return w.has("index.bank"); }

    // pulls 50 Hz content toward the closest things the singer said in training
    void retrieve(Device & dev, std::vector<float> & content, const std::vector<float> & f0, float rate) const {
        const int                T = (int) (content.size() / kContent), K = (int) w.get("index.unit")->ne[1], piece = 1024;
        std::vector<float>       bank;
        const std::vector<float> voiced = [&] {
            std::vector<float> v(f0.size());
            for (size_t i = 0; i < f0.size(); i++) v[i] = f0[i] > 1.0f ? 1.0f : 0.0f;
            return stretch(v.data(), (int) v.size(), T);
        }();
        {
            Graph         g(dev);
            ggml_tensor * b = ggml_cast(g.ctx, w.get("index.bank"), GGML_TYPE_F32);
            g.run({ b });
            bank = Graph::read(b);
        }
        for (int s = 0; s < T; s += piece) {
            const int          n = std::min(piece, T - s);
            std::vector<float> unit((size_t) n * kContent), size(n);
            for (int t = 0; t < n; t++) {
                const float * q   = content.data() + (size_t) (s + t) * kContent;
                double        sum = 0;
                for (int i = 0; i < kContent; i++) sum += (double) q[i] * q[i];
                size[t] = (float) std::sqrt(sum);
                for (int i = 0; i < kContent; i++) unit[(size_t) t * kContent + i] = q[i] / std::max(1e-12f, size[t]);
            }
            std::vector<float> sim;
            {
                Graph         g(dev);
                ggml_tensor * m = ggml_mul_mat(g.ctx, w.get("index.unit"), g.input(unit.data(), GGML_TYPE_F32, kContent, n));
                g.run({ m });
                sim = Graph::read(m);
            }
            parallel_for(n, [&](int t0, int t1) {
                std::vector<int>    order(K);
                std::vector<double> mix(kContent);
                for (int t = t0; t < t1; t++) {
                    const float * row = sim.data() + (size_t) t * K;
                    const int     k   = std::min(8, K);
                    std::iota(order.begin(), order.end(), 0);
                    std::partial_sort(order.begin(), order.begin() + k, order.end(), [&](int a, int b) { return row[a] > row[b]; });
                    double total = 0, norm = 0, along = 0;
                    std::fill(mix.begin(), mix.end(), 0.0);
                    for (int j = 0; j < k; j++) {
                        const double d = std::max(1e-6, 2.0 - 2.0 * row[order[j]]), weight = 1.0 / std::max(1e-12, d * d);
                        const float * v = bank.data() + (size_t) order[j] * kContent;
                        total += weight;
                        for (int i = 0; i < kContent; i++) mix[i] += weight * v[i];
                    }
                    float * q = content.data() + (size_t) (s + t) * kContent;
                    for (int i = 0; i < kContent; i++) {
                        mix[i] /= total;
                        norm += mix[i] * mix[i];
                        along += mix[i] * q[i];
                    }
                    norm               = std::max(1e-8, std::sqrt(norm));
                    const double close = std::clamp((along / norm / std::max(1e-12f, size[t]) - 0.72) / 0.20, 0.0, 1.0);
                    const double r     = rate * close * close * (0.35 + 0.65 * voiced[s + t]);
                    for (int i = 0; i < kContent; i++) q[i] = (float) (r * mix[i] * size[t] / norm + (1 - r) * q[i]);
                }
            }, 8);
        }
    }

    // pitch and noise are 48 kHz curves for the same frames, turns is where the oscillator was before them
    std::vector<float> run(Device & dev, const float * content, const Controls & c, const std::vector<float> & pitch, const float * noise, double turns, int speaker, float breath) const {
        const int          T = c.frames(), S = T * 2 + 1;
        const size_t       samples = (size_t) T * kHop;
        std::vector<float> sil(T), gate(T), prosody((size_t) T * 19);
        std::vector<float> note(T), loud(T);
        for (int t = 0; t < T; t++) {
            const float voiced = c.f0[t] > 1.0f ? 1.0f : 0.0f;
            sil[t]             = 1.0f / (1.0f + std::exp(-(c.energy[t] - quiet) / slope));
            gate[t]            = voiced * (0.35f + 0.65f * std::clamp(c.conf[t], 0.0f, 1.0f)) * sil[t];
            note[t]            = (std::log2(std::max(30.0f, c.f0[t])) - std::log2(200.0f)) / 2.0f * voiced;
            loud[t]            = std::clamp((c.energy[t] + 80.0f) / 80.0f, 0.0f, 1.0f);
            float * p          = prosody.data() + (size_t) t * 19;
            *p++               = note[t];
            *p++               = t ? (note[t] - note[t - 1]) * voiced : 0.0f;
            *p++               = voiced;
            *p++               = std::clamp(c.conf[t], 0.0f, 1.0f);
            for (int k = 0; k < 6; k++) {
                const float a = (float) ((1 << k) * kPi) * note[t];
                *p++          = std::sin(a) * voiced;
                *p++          = std::cos(a) * voiced;
            }
            *p++ = loud[t];
            *p++ = t ? loud[t] - loud[t - 1] : 0.0f;
            *p++ = (1.0f - voiced) * std::clamp((c.hf[t] - c.energy[t] + 30.0f) / 30.0f, 0.0f, 1.0f) * sil[t];
        }
        // channels are 2 harmonic then 3 noise, planes are [frames][channel][bins]
        std::vector<Cpx> * z = room.z;
        auto &             seen = room.seen, & hr = room.hr, & hi = room.hi, & nr = room.nr, & ni = room.ni, & re = room.re, & im = room.im;
        {
            const Source src = make_source(pitch, noise, gate, sil, turns, top_hz);
            for (auto & v : room.z) v.resize((size_t) S * kBins);
            stft.forward(src.harm[0].data(), src.harm[1].data(), samples, z[0].data(), z[1].data());
            stft.forward(src.noise[1].data(), src.noise[2].data(), samples, z[3].data(), z[4].data());
            stft.forward(src.noise[0].data(), nullptr, samples, z[2].data(), nullptr);
            auto split = [&](int from, int count, std::vector<float> & re, std::vector<float> & im) {
                re.resize((size_t) S * count * kBins);
                im.resize(re.size());
                parallel_for(S, [&](int s0, int s1) {
                    for (int s = s0; s < s1; s++)
                        for (int ch = 0; ch < count; ch++) {
                            const Cpx * in = z[from + ch].data() + (size_t) s * kBins;
                            float *     a  = re.data() + ((size_t) s * count + ch) * kBins, * b = im.data() + ((size_t) s * count + ch) * kBins;
                            for (int k = 0; k < kBins; k++) {
                                a[k] = in[k].re;
                                b[k] = in[k].im;
                            }
                        }
                }, 64);
            };
            split(0, 2, hr, hi);
            split(2, 3, nr, ni);
            seen.resize((size_t) 3 * S * kSpec);
            parallel_for(S, [&](int s0, int s1) {
                for (int s = s0; s < s1; s++)
                    for (int ch = 0; ch < 3; ch++) {
                        const Cpx * in    = z[ch].data() + (size_t) s * kBins;
                        auto        level = [&](int k) { return std::log(std::max(1e-5f, std::sqrt(in[k].re * in[k].re + in[k].im * in[k].im))); };
                        for (int f = 0; f < kSpec; f++) {
                            const double at = (f + 0.5) * kBins / kSpec - 0.5;
                            const int    a  = (int) at;
                            const float  m  = (float) (at - a);
                            seen[((size_t) ch * S + s) * kSpec + f] = level(a) * (1.0f - m) + level(std::min(a + 1, kBins - 1)) * m;
                        }
                    }
            }, 64);
        }
        {
            Graph         g(dev);
            ggml_tensor * out = filter(g, shape(g, content, prosody.data(), seen.data(), T, S, speaker), hr, hi, nr, ni, S, breath);
            ggml_tensor * a = ggml_view_2d(g.ctx, out, kBins, S, out->nb[1], 0), * b = ggml_view_2d(g.ctx, out, kBins, S, out->nb[1], (size_t) S * out->nb[1]);
            a = ggml_cont(g.ctx, a);
            b = ggml_cont(g.ctx, b);
            g.run({ a, b });
            Graph::read(a, re);
            Graph::read(b, im);
        }
        const std::vector<float> hush = stretch(sil.data(), T, S), soft = stretch(sil.data(), T, (int) samples);
        parallel_for(S, [&](int s0, int s1) {
            for (int s = s0; s < s1; s++)
                for (int k = 0; k < kBins; k++) {
                    re[(size_t) s * kBins + k] *= hush[s];
                    im[(size_t) s * kBins + k] *= hush[s];
                }
        }, 64);
        std::vector<float> wav = stft.inverse(re.data(), im.data(), S, samples);
        for (size_t i = 0; i < samples; i++) {
            const float size = std::fabs(wav[i]);
            if (size > 0.85f) wav[i] = std::copysign(0.85f + 0.145f * std::tanh((size - 0.85f) / 0.145f), wav[i]);
            wav[i] *= soft[i];
        }
        return wav;
    }

  private:
    struct Film {
        ggml_tensor * scale, * shift;
    };

    Film film(Graph & g, const std::string & p, ggml_tensor * spk) const {
        ggml_tensor * f = g.linear(spk, w.get(p + "film.weight"), w.get(p + "film.bias"));
        const int64_t n = f->ne[0] / 2;
        return { ggml_view_1d(g.ctx, f, n, 0), ggml_view_1d(g.ctx, f, n, (size_t) n * f->nb[0]) };
    }

    ggml_tensor * gated(Graph & g, ggml_tensor * h, const std::string & p) const {
        ggml_tensor * u    = g.linear(h, w.get(p + "pw1.weight"), w.get(p + "pw1.bias"));
        const int64_t half = u->ne[0] / 2;
        ggml_tensor * a = ggml_cont(g.ctx, ggml_view_3d(g.ctx, u, half, u->ne[1], u->ne[2], u->nb[1], u->nb[2], 0));
        ggml_tensor * b = ggml_cont(g.ctx, ggml_view_3d(g.ctx, u, half, u->ne[1], u->ne[2], u->nb[1], u->nb[2], (size_t) half * u->nb[0]));
        return ggml_mul(g.ctx, g.linear(ggml_mul(g.ctx, ggml_silu(g.ctx, a), b), w.get(p + "pw2.weight"), w.get(p + "pw2.bias")), w.get(p + "gamma"));
    }

    // x is [hidden, frames]
    ggml_tensor * block(Graph & g, ggml_tensor * x, const std::string & p, int dilation, int ahead, ggml_tensor * spk) const {
        ggml_context * c = g.ctx;
        ggml_tensor *  k = w.get(p + "dwconv.weight");
        const int      pad = (int) (k->ne[0] - 1) * dilation, T = (int) x->ne[1];
        ggml_tensor *  h = ggml_pad_ext(c, g.swap(x), pad - ahead, ahead, 0, 0, 0, 0, 0, 0);
        h                = ggml_conv_2d_dw_direct(c, k, ggml_reshape_3d(c, h, T + pad, 1, hidden), 1, 1, 0, 0, dilation, 1);
        h                = ggml_add(c, g.swap(ggml_reshape_2d(c, h, T, hidden)), w.get(p + "dwconv.bias"));
        h                = g.norm(h, w.get(p + "norm.weight"), w.get(p + "norm.bias"), 1e-6f);
        const Film f     = film(g, p, spk);
        return ggml_add(c, x, gated(g, ggml_add(c, ggml_add(c, h, ggml_mul(c, h, f.scale)), f.shift), p));
    }

    // x is [bands, channels, frames]
    ggml_tensor * spec_block(Graph & g, ggml_tensor * x, const std::string & p, int ahead, ggml_tensor * spk) const {
        ggml_context * c = g.ctx;
        const int64_t  F = x->ne[0], C = x->ne[1], S = x->ne[2];
        ggml_tensor *  h = ggml_pad_ext(c, ggml_cont(c, ggml_permute(c, x, 0, 2, 1, 3)), 3, 3, 2 - ahead, ahead, 0, 0, 0, 0);
        h                = ggml_add(c, ggml_conv_2d_dw_direct(c, w.get(p + "dw.weight"), h, 1, 1, 0, 0, 1, 1), g.per_channel(w.get(p + "dw.bias")));
        h                = ggml_cont_3d(c, ggml_permute(c, h, 0, 2, 1, 3), F * C / 8, 8, S);
        h                = g.swap(ggml_reshape_3d(c, ggml_norm(c, h, 1e-5f), F, C, S));
        h                = ggml_add(c, ggml_mul(c, h, w.get(p + "norm.weight")), w.get(p + "norm.bias"));
        const Film f     = film(g, p, spk);
        return ggml_add(c, x, g.swap(gated(g, ggml_add(c, ggml_add(c, h, ggml_mul(c, h, f.scale)), f.shift), p)));
    }

    // the filter settings, [erb bands, 15, stft frames]
    ggml_tensor * shape(Graph & g, const float * content, const float * prosody, const float * seen, int T, int S, int speaker) const {
        ggml_context * c   = g.ctx;
        auto           lin = [&](ggml_tensor * x, const std::string & n) { return g.linear(x, w.get(n + ".weight"), w.get(n + ".bias")); };
        auto           ln  = [&](ggml_tensor * x, const std::string & n) { return g.norm(x, w.get(n + ".weight"), w.get(n + ".bias"), 1e-5f); };
        ggml_tensor *  z   = ln(lin(ln(g.input(content, GGML_TYPE_F32, kContent, T), "content_norm"), "content_down.0"), "content_down.1");
        ggml_tensor *  p   = lin(ggml_silu(c, lin(g.input(prosody, GGML_TYPE_F32, 19, T), "prosody_proj.0")), "prosody_proj.2");
        ggml_tensor *  h   = ln(ggml_add(c, lin(z, "content_up"), p), "in_norm");
        ggml_tensor *  emb = w.get("timbre_bank.global_emb"), * keys = w.get("timbre_bank.proto_keys"), * values = w.get("timbre_bank.proto_values");
        const int64_t  dim = emb->ne[0], heads = 4, each = dim / heads, count = keys->ne[1];
        ggml_tensor *  spk = ggml_view_1d(c, emb, dim, (size_t) speaker * emb->nb[1]);
        {
            ggml_tensor * q = ggml_permute(c, ggml_reshape_3d(c, lin(h, "timbre_bank.q_proj"), each, heads, T), 0, 2, 1, 3);
            ggml_tensor * k = ggml_cont(c, ggml_permute(c, ggml_reshape_3d(c, keys, each, heads, count), 0, 2, 1, 3));
            ggml_tensor * v = ggml_view_3d(c, values, each, heads, count, each * values->nb[0], dim * values->nb[0], (size_t) speaker * values->nb[1]);
            v               = ggml_cont(c, ggml_permute(c, v, 1, 2, 0, 3));
            ggml_tensor * a = ggml_soft_max_ext(c, ggml_mul_mat(c, k, q), nullptr, 1.0f / std::sqrt((float) each), 0.0f);
            a               = ggml_cont_2d(c, ggml_permute(c, ggml_mul_mat(c, v, a), 0, 2, 1, 3), dim, T);
            h               = ggml_add(c, h, lin(a, "timbre_bank.out_proj"));
        }
        static const int wide[8] = { 1, 2, 4, 8, 1, 2, 4, 8 }, fine[4] = { 1, 2, 1, 2 };
        for (int i = 0; i < enc; i++) h = block(g, h, "enc_blocks." + std::to_string(i) + ".", wide[i % 8], i % 8 < 2 ? 1 : 0, spk);
        h = g.stretch_rows(h, S);
        for (int i = 0; i < dec; i++) h = block(g, h, "dec_1d_blocks." + std::to_string(i) + ".", fine[i % 4], i == 0 ? 1 : 0, spk);
        ggml_tensor * f = lin(h, "latent_to_2d");
        f               = ggml_reshape_3d(c, f, kSpec, f->ne[0] / kSpec, S);
        ggml_tensor * where = ggml_repeat_4d(c, ggml_reshape_3d(c, w.get("freq_coords"), kSpec, 1, 2), kSpec, S, 2, 1);
        ggml_tensor * in    = ggml_concat(c, g.input(seen, GGML_TYPE_F32, kSpec, S, 3), where, 2);
        in                  = ggml_add(c, ggml_conv_2d(c, w.get("src_to_2d.weight"), in, 1, 1, 1, 1, 1, 1), g.per_channel(w.get("src_to_2d.bias")));
        f                   = ggml_add(c, f, ggml_cont(c, ggml_permute(c, in, 0, 2, 1, 3)));
        for (int i = 0; i < spec; i++) f = spec_block(g, f, "spec_2d_blocks." + std::to_string(i) + ".", i == 0 ? 1 : 0, spk);
        f = ggml_interpolate(c, g.swap(lin(g.swap(f), "head_2d")), kErb, kOut, S, 1, GGML_SCALE_MODE_BILINEAR);
        return ggml_add(c, ggml_reshape_3d(c, lin(h, "head_1d"), kErb, kOut, S), f);
    }

    // shapes the source spectra with those settings, the result is [bins, frames then frames] real part first
    ggml_tensor * filter(Graph & g, ggml_tensor * p, const std::vector<float> & hr, const std::vector<float> & hi, const std::vector<float> & nr, const std::vector<float> & ni, int S,
                         float breath) const {
        ggml_context * c = g.ctx;
        ggml_tensor *  erb = w.get("w_erb"), * phase = w.get("w_minphase");
        auto           pick = [&](int first, int count, int every) { return ggml_cont(c, ggml_view_3d(c, p, kErb, count, S, every * p->nb[1], p->nb[2], first * p->nb[1])); };
        auto           sum  = [&](ggml_tensor * x) {
            ggml_tensor * out = nullptr;
            for (int64_t i = 0; i < x->ne[1]; i++) {
                ggml_tensor * part = ggml_cont(c, ggml_view_2d(c, x, kBins, S, x->nb[2], (size_t) i * x->nb[1]));
                out                = out ? ggml_add(c, out, part) : part;
            }
            return out;
        };
        auto apply = [&](ggml_tensor * fr, ggml_tensor * fi, const std::vector<float> & r, const std::vector<float> & i, ggml_tensor ** im) {
            ggml_tensor * a = g.input(r.data(), GGML_TYPE_F32, kBins, fr->ne[1], S), * b = g.input(i.data(), GGML_TYPE_F32, kBins, fr->ne[1], S);
            *im = sum(ggml_add(c, ggml_mul(c, a, fi), ggml_mul(c, b, fr)));
            return sum(ggml_sub(c, ggml_mul(c, a, fr), ggml_mul(c, b, fi)));
        };
        ggml_tensor * level = ggml_clamp(c, pick(0, 2, 1), -12.0f, 4.5f), * bend = ggml_scale(c, ggml_tanh(c, pick(2, 2, 1)), (float) kPi);
        ggml_tensor * size = ggml_exp(c, ggml_mul_mat(c, erb, level)), * angle = ggml_add(c, ggml_mul_mat(c, phase, level), ggml_mul_mat(c, erb, bend));
        ggml_tensor * him, * nim;
        ggml_tensor * hre  = apply(ggml_mul(c, size, ggml_cos(c, angle)), ggml_mul(c, size, ggml_sin(c, angle)), hr, hi, &him);
        ggml_tensor * loud = ggml_exp(c, ggml_mul_mat(c, erb, ggml_clamp(c, pick(4, 3, 3), -12.0f, 4.5f)));
        ggml_tensor * x = ggml_mul_mat(c, erb, pick(5, 3, 3)), * y = ggml_mul_mat(c, erb, pick(6, 3, 3));
        ggml_tensor * len  = ggml_sqrt(c, ggml_scale_bias(c, ggml_add(c, ggml_mul(c, x, x), ggml_mul(c, y, y)), 1.0f, 1e-6f));
        loud               = ggml_scale(c, ggml_div(c, loud, len), breath);
        ggml_tensor * nre  = apply(ggml_mul(c, loud, x), ggml_mul(c, loud, y), nr, ni, &nim);
        return ggml_concat(c, ggml_add(c, hre, nre), ggml_add(c, him, nim), 1);
    }
};

}  // namespace hsvc
