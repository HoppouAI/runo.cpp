// rmvpe pitch model at 100 Hz, its unet runs on the gpu and the recurrent layer on the cpu
#pragma once

#include "dsp.h"
#include "net.h"

#include <functional>

namespace hsvc {

struct Rmvpe {
    static constexpr int kMels = 128, kBins = 513, kNotes = 360, kGru = 256, kWindow = 4992, kContext = 512;

    const Weights &                  w;
    Stft                             stft;
    std::vector<float>               bank;
    std::vector<std::pair<int, int>> span;
    struct Gru {
        std::vector<float> r, b;
    } gru[2];

    explicit Rmvpe(const Weights & weights) : w(weights), stft(1024, 160, 1024) {
        bank = w.floats("mel");
        for (int m = 0; m < kMels; m++) {
            int lo = kBins, hi = 0;
            for (int k = 0; k < kBins; k++)
                if (bank[(size_t) m * kBins + k] != 0) {
                    lo = std::min(lo, k);
                    hi = k + 1;
                }
            span.push_back({ lo, hi });
        }
        for (int d = 0; d < 2; d++) {
            const std::string p = d ? "gru.bwd." : "gru.fwd.";
            gru[d]              = { w.floats(p + "r"), w.floats(p + "b") };
        }
    }

    // f0 is 0 where no note stands out, conf is how much the loudest note does
    void run(Device & dev, const std::vector<float> & wav, int frames, std::vector<float> & f0, std::vector<float> & conf, const std::function<void(double)> & step) const {
        int                      n   = 0;
        const std::vector<float> mel = listen(wav, n);
        f0.assign(n, 0.0f);
        conf.assign(n, 0.0f);
        for (int s = 0; s < n; s += kWindow) {
            const int end = std::min(n, s + kWindow), left = std::max(0, s - kContext), right = std::min(n, end + kContext);
            const int size = (right - left + 31) / 32 * 32;
            // the unet halves time five times, so the end is mirrored up to a size that allows it
            std::vector<float> part((size_t) size * kMels);
            for (int i = 0; i < size; i++) {
                int t = left + i;
                if (t >= n) t = std::max(0, 2 * (n - 1) - t);
                std::copy_n(mel.begin() + (int64_t) t * kMels, kMels, part.begin() + (int64_t) i * kMels);
            }
            const std::vector<float> notes = hear(dev, part, size);
            for (int t = s; t < end; t++) decide(notes.data() + (size_t) (t - left) * kNotes, f0[t], conf[t]);
            step((double) end / n);
        }
        f0.resize(frames, f0.back());
        conf.resize(frames, conf.back());
    }

  private:
    // log mels as [frames][mels]
    std::vector<float> listen(const std::vector<float> & wav, int & n) const {
        n = stft.frames(wav.size());
        std::vector<Cpx> spec((size_t) n * kBins);
        stft.forward(wav.data(), nullptr, wav.size(), spec.data(), nullptr);
        std::vector<float> mel((size_t) n * kMels);
        parallel_for(n, [&](int t0, int t1) {
            std::vector<float> mag(kBins);
            for (int t = t0; t < t1; t++) {
                const Cpx * x = spec.data() + (size_t) t * kBins;
                for (int k = 0; k < kBins; k++) mag[k] = std::sqrt(x[k].re * x[k].re + x[k].im * x[k].im);
                for (int m = 0; m < kMels; m++) {
                    const float * row = bank.data() + (size_t) m * kBins;
                    float         sum = 0;
                    for (int k = span[m].first; k < span[m].second; k++) sum += row[k] * mag[k];
                    mel[(size_t) t * kMels + m] = std::log(std::max(sum, 1e-5f));
                }
            }
        }, 32);
        return mel;
    }

    std::vector<float> hear(Device & dev, const std::vector<float> & mel, int T) const {
        std::vector<float> fed[2];
        {
            Graph          g(dev);
            ggml_context * c    = g.ctx;
            auto           norm = [&](ggml_tensor * x, const std::string & p) { return ggml_add(c, ggml_mul(c, x, g.per_channel(w.get(p + ".scale"))), g.per_channel(w.get(p + ".shift"))); };
            auto           conv = [&](ggml_tensor * x, const std::string & p, int pad) { return ggml_conv_2d(c, w.get(p + ".weight"), x, 1, 1, pad, pad, 1, 1); };
            auto           stack = [&](ggml_tensor * x, const std::string & p) {
                for (int i = 0; i < 4; i++) {
                    const std::string b = p + std::to_string(i) + ".";
                    ggml_tensor *     y = ggml_relu(c, norm(conv(x, b + "conv.0", 1), b + "conv.1"));
                    y                   = ggml_relu(c, norm(conv(y, b + "conv.3", 1), b + "conv.4"));
                    if (w.has(b + "shortcut.weight")) x = ggml_add(c, conv(x, b + "shortcut", 0), g.per_channel(w.get(b + "shortcut.bias")));
                    x = ggml_add(c, y, x);
                }
                return x;
            };
            ggml_tensor *              x = norm(g.input(mel.data(), GGML_TYPE_F32, kMels, T), "unet.encoder.bn");
            std::vector<ggml_tensor *> skips;
            for (int i = 0; i < 5; i++) {
                x = stack(x, "unet.encoder.layers." + std::to_string(i) + ".conv.");
                skips.push_back(x);
                x = ggml_pool_2d(c, x, GGML_OP_POOL_AVG, 2, 2, 2, 2, 0, 0);
            }
            for (int i = 0; i < 4; i++) x = stack(x, "unet.intermediate.layers." + std::to_string(i) + ".conv.");
            for (int i = 0; i < 5; i++) {
                const std::string p    = "unet.decoder.layers." + std::to_string(i) + ".";
                ggml_tensor *     skip = skips[4 - i], * up = ggml_conv_transpose_2d_p0(c, w.get(p + "conv1.0.weight"), x, 2);
                // torch pads this one by 1 and adds 1 at the end, which is the full result without its first row and column
                up = ggml_cont(c, ggml_view_3d(c, up, skip->ne[0], skip->ne[1], up->ne[2], up->nb[1], up->nb[2], up->nb[0] + up->nb[1]));
                x  = stack(ggml_concat(c, ggml_relu(c, norm(up, p + "conv1.1")), skip, 2), p + "conv2.");
            }
            x                = ggml_add(c, conv(x, "cnn", 1), g.per_channel(w.get("cnn.bias")));
            x                = ggml_reshape_2d(c, ggml_cont(c, ggml_permute(c, x, 0, 2, 1, 3)), 3 * kMels, T);
            ggml_tensor * wf = ggml_mul_mat(c, w.get("gru.fwd.w"), x), * wb = ggml_mul_mat(c, w.get("gru.bwd.w"), x);
            g.run({ wf, wb });
            fed[0] = Graph::read(wf);
            fed[1] = Graph::read(wb);
        }
        std::vector<float> states((size_t) T * 2 * kGru);
        parallel_for(2, [&](int d0, int d1) {
            for (int d = d0; d < d1; d++) recur(d, T, fed[d], states);
        });
        Graph         g(dev);
        ggml_tensor * out = ggml_sigmoid(g.ctx, g.linear(g.input(states.data(), GGML_TYPE_F32, 2 * kGru, T), w.get("out.weight"), w.get("out.bias")));
        g.run({ out });
        return Graph::read(out);
    }

    // lanes added side by side, a plain sum would not get vectorized
    static float dot(const float * a, const float * b) {
        float lane[16] = {};
        for (int i = 0; i < kGru; i += 16)
            for (int k = 0; k < 16; k++) lane[k] += a[i + k] * b[i + k];
        float sum = 0;
        for (float v : lane) sum += v;
        return sum;
    }

    // torch gru, gates ordered reset update new, b already holds both biases
    void recur(int d, int T, const std::vector<float> & fed, std::vector<float> & out) const {
        const float *      r = gru[d].r.data(), * b = gru[d].b.data();
        std::vector<float> h(kGru, 0.0f), s(3 * kGru);
        auto               sig = [](float v) { return 1.0f / (1.0f + std::exp(-v)); };
        for (int i = 0; i < T; i++) {
            const int     t = d ? T - 1 - i : i;
            const float * x = fed.data() + (size_t) t * 3 * kGru;
            for (int k = 0; k < 3 * kGru; k++) s[k] = dot(r + (size_t) k * kGru, h.data());
            for (int k = 0; k < kGru; k++) {
                const float reset = sig(x[k] + s[k] + b[k]), keep = sig(x[kGru + k] + s[kGru + k] + b[kGru + k]);
                // the reset gate also scales the recurrent bias, so that one is kept apart
                const float next = std::tanh(x[2 * kGru + k] + b[2 * kGru + k] + reset * (s[2 * kGru + k] + b[3 * kGru + k]));
                h[k]             = (1 - keep) * next + keep * h[k];
            }
            std::copy(h.begin(), h.end(), out.begin() + (int64_t) (((size_t) t * 2 + d) * kGru));
        }
    }

    static void decide(const float * x, float & f0, float & conf) {
        const int top = (int) (std::max_element(x, x + kNotes) - x);
        conf          = x[top];
        if (conf <= 0.03f) return;
        double sum = 0, weight = 0;
        for (int i = std::max(0, top - 4); i <= std::min(kNotes - 1, top + 4); i++) {
            sum += (double) x[i] * (20.0 * i + 1997.3794084376191);
            weight += x[i];
        }
        f0 = (float) (10.0 * std::pow(2.0, sum / weight / 1200.0));
    }
};

}  // namespace hsvc
