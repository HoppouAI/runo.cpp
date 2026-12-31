// hears which effects are on a vocal: a cnn14 over log mels, its embeddings sit close when two sounds went through a similar chain
#pragma once

#include "../hsvc/dsp.h"
#include "../hsvc/net.h"

#include <memory>
#include <string>
#include <vector>

namespace runo::studio {

// left and right of one excerpt, every clip in a batch has the same length
struct Clip {
    std::vector<float> left, right;
};

class FxEncoder {
  public:
    FxEncoder(const std::string & path, hsvc::Device & dev) : w_(path, "runo-fx-encoder", &dev), dev_(dev), fft_(w_.u32("fx.fft")) {
        name     = w_.text("fx.name");
        rate     = w_.u32("fx.rate");
        hop_     = w_.u32("fx.hop");
        mels_    = w_.u32("fx.mels");
        mid_side = w_.u32("fx.mid_side") != 0;
        window_  = w_.floats("window");
        mel_     = w_.floats("mel");
        const int bins = fft_.n / 2 + 1;
        if ((int) window_.size() != fft_.n || mel_.size() != (size_t) mels_ * bins) throw std::runtime_error(path + " has a bad filterbank");
        for (int m = 0; m < mels_; m++) {
            const float * row  = mel_.data() + (size_t) m * bins;
            int           from = 0, to = bins;
            while (from < to && row[from] == 0) from++;
            while (to > from && row[to - 1] == 0) to--;
            span_.push_back({ from, to });
        }
        for (const char * part : { "mid", "side", "pool", "head.0", "head.1" })
            if (w_.has(std::string(part) + ".weight")) heads_.push_back({ part, w_.floats(std::string(part) + ".weight"), w_.floats(std::string(part) + ".bias") });
        if (heads_.size() != (mid_side ? 2u : 3u)) throw std::runtime_error(path + " has no head");
    }

    size_t bytes() const { return w_.bytes(); }

    std::vector<std::string> parts() const { return mid_side ? std::vector<std::string>{ "mid", "side" } : std::vector<std::string>{ "stereo" }; }

    // two log mel pictures per clip, a and b are left and right or mid and side
    struct Pictures {
        size_t             clips  = 0;
        int                frames = 0;
        std::vector<float> data;
    };

    // clips are 48 kHz, this part only uses the cpu and several requests can do it at once
    Pictures draw(const std::vector<Clip> & clips) const {
        Pictures out;
        for (const Clip & c : clips) {
            std::vector<float> l = hsvc::resample(c.left, 48000, rate), r = hsvc::resample(c.right, 48000, rate);
            float              top = 1e-8f;
            for (size_t i = 0; i < l.size(); i++) top = std::max({ top, std::fabs(l[i]), std::fabs(r[i]) });
            for (size_t i = 0; i < l.size(); i++) {
                const float a = l[i] / top, b = r[i] / top;
                l[i] = mid_side ? (a + b) / 2 : a;
                r[i] = mid_side ? (a - b) / 2 : b;
            }
            out.frames       = (int) (l.size() / hop_) + 1;
            const size_t one = (size_t) out.frames * mels_, at = out.data.size();
            out.data.resize(at + one * 2);
            picture(l, out.data.data() + at, out.frames);
            picture(r, out.data.data() + at + one, out.frames);
            out.clips++;
        }
        return out;
    }

    // one unit vector per part for every clip
    std::vector<std::vector<std::vector<float>>> listen(const Pictures & seen) {
        std::vector<std::vector<std::vector<float>>> out;
        const size_t                                 step = mid_side ? kImages / 2 : kImages;
        for (size_t at = 0; at < seen.clips; at += step) run(seen, at, std::min(step, seen.clips - at), out);
        return out;
    }

    std::string name;
    int         rate     = 0;
    bool        mid_side = false;

  private:
    // the first layers are big, more pictures at once only costs memory
    static constexpr size_t kImages = 4;
    static constexpr int    kWidth  = 2048;

    struct Head {
        std::string        name;
        std::vector<float> weight, bias;
    };

    std::vector<float> apply(const Head & h, const std::vector<float> & x, bool relu) const {
        std::vector<float> y(h.bias);
        for (size_t i = 0; i < y.size(); i++) {
            const float * row = h.weight.data() + i * x.size();
            for (size_t k = 0; k < x.size(); k++) y[i] += row[k] * x[k];
            if (relu) y[i] = std::max(0.0f, y[i]);
        }
        return y;
    }

    static std::vector<float> unit(std::vector<float> v) {
        double sum = 0;
        for (float x : v) sum += (double) x * x;
        const float by = (float) (1 / std::max(1e-12, std::sqrt(sum)));
        for (float & x : v) x *= by;
        return v;
    }

    // log mels of one channel squeezed into -1 to 1
    void picture(const std::vector<float> & x, float * out, int frames) const {
        const int n = fft_.n, bins = n / 2 + 1;
        hsvc::parallel_for(frames, [&, n, bins](int f0, int f1) {
            std::vector<hsvc::Cpx> in(n), all(n);
            std::vector<float>     power(bins);
            for (int f = f0; f < f1; f++) {
                for (int i = 0; i < n; i++) {
                    int64_t at = std::abs((int64_t) f * hop_ - n / 2 + i);
                    if (at >= (int64_t) x.size()) at = 2 * ((int64_t) x.size() - 1) - at;
                    in[i] = { x[at] * window_[i], 0 };
                }
                fft_.run(in.data(), all.data());
                for (int k = 0; k < bins; k++) power[k] = all[k].re * all[k].re + all[k].im * all[k].im;
                for (int m = 0; m < mels_; m++) {
                    const float * row = mel_.data() + (size_t) m * bins;
                    float         sum = 0;
                    for (int k = span_[m].first; k < span_[m].second; k++) sum += row[k] * power[k];
                    const float db                 = 10 * std::log10(std::max(sum, 1e-10f));
                    out[(size_t) f * mels_ + m] = (std::clamp(db, -80.0f, 40.0f) + 80) / 60 - 1;
                }
            }
        }, 16);
    }

    void run(const Pictures & seen_, size_t first, size_t count, std::vector<std::vector<std::vector<float>>> & out) {
        const int     channels = mid_side ? 1 : 2, images = (int) count * 2 / channels;
        const float * pictures = seen_.data.data() + first * 2 * (size_t) seen_.frames * mels_;

        hsvc::Graph   g(dev_);
        ggml_tensor * x = g.input(pictures, GGML_TYPE_F32, mels_, seen_.frames, channels, images);
        for (int b = 0; b < 6; b++) {
            for (int c = 0; c < 2; c++) {
                const std::string at = "block." + std::to_string(b) + "." + std::to_string(c);
                x                    = ggml_conv_2d(g.ctx, w_.get(at + ".weight"), x, 1, 1, 1, 1, 1, 1);
                x                    = ggml_relu(g.ctx, ggml_add(g.ctx, x, g.per_channel(w_.get(at + ".bias"))));
            }
            if (b < 5) x = ggml_pool_2d(g.ctx, x, GGML_OP_POOL_AVG, 2, 2, 2, 2, 0, 0);
        }
        x = ggml_mean(g.ctx, x);
        g.run({ x });
        const std::vector<float> seen = hsvc::Graph::read(x);
        const int                T    = (int) x->ne[1];
        std::vector<std::vector<float>> pooled;
        for (int i = 0; i < images; i++) {
            std::vector<float> v(kWidth);
            for (int c = 0; c < kWidth; c++) {
                const float * row = seen.data() + ((size_t) i * kWidth + c) * T;
                float         sum = 0, top = row[0];
                for (int t = 0; t < T; t++) {
                    sum += row[t];
                    top = std::max(top, row[t]);
                }
                v[c] = top + sum / (float) T;
            }
            pooled.push_back(std::move(v));
        }
        for (size_t i = 0; i < count; i++) {
            if (mid_side) out.push_back({ unit(apply(heads_[0], pooled[i * 2], false)), unit(apply(heads_[1], pooled[i * 2 + 1], false)) });
            else out.push_back({ unit(apply(heads_[2], apply(heads_[1], apply(heads_[0], pooled[i], true), true), false)) });
        }
    }

    hsvc::Weights                    w_;
    hsvc::Device &                   dev_;
    hsvc::Fft                        fft_;
    int                              hop_ = 0, mels_ = 0;
    std::vector<float>               window_, mel_;
    std::vector<std::pair<int, int>> span_;
    std::vector<Head>                heads_;
};

}  // namespace runo::studio
