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
        if (fft_.n < 8 || (fft_.n & (fft_.n - 1)) != 0 || (int) window_.size() != fft_.n || mel_.size() != (size_t) mels_ * bins) throw std::runtime_error(path + " has a bad filterbank");
        for (int m = 0; m < mels_; m++) {
            const float * row  = mel_.data() + (size_t) m * bins;
            int           from = 0, to = bins;
            while (from < to && row[from] == 0) from++;
            while (to > from && row[to - 1] == 0) to--;
            span_.push_back({ from, to });
        }
        for (const char * part : { "mid", "side", "pool", "head.0", "head.1" })
            if (w_.has(std::string(part) + ".weight")) heads_.push_back({ w_.get(std::string(part) + ".weight"), w_.get(std::string(part) + ".bias") });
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
    static constexpr int kWidth = 2048;
    static constexpr int S      = hsvc::PowerFft::kSeveral;  // frames drawn at once

    // the first layers are big, more pictures at once only costs memory
    static constexpr size_t kImages = 8;

    struct Head {
        ggml_tensor *weight, *bias;
    };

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
        hsvc::parallel_for((frames + S - 1) / S, [&, n, bins](int g0, int g1) {
            std::vector<float> in((size_t) n * S), work, power((size_t) bins * S), edges((size_t) n * S);
            for (int g = g0; g < g1; g++) {
                const int     f0 = g * S, held = std::min(S, frames - f0);
                const float * from_[S];
                for (int j = 0; j < S; j++) {
                    const int64_t from = (int64_t) (f0 + std::min(j, held - 1)) * hop_ - n / 2;
                    from_[j]           = x.data() + from;
                    if (from >= 0 && from + n <= (int64_t) x.size()) continue;
                    float * edge = edges.data() + (size_t) j * n;
                    for (int i = 0; i < n; i++) {
                        int64_t at = std::abs(from + i);
                        if (at >= (int64_t) x.size()) at = 2 * ((int64_t) x.size() - 1) - at;
                        edge[i] = x[at];
                    }
                    from_[j] = edge;
                }
                hsvc::weave(from_, window_.data(), n, in.data());
                fft_.run_several(in.data(), work, power.data());
                for (int m = 0; m < mels_; m++) {
                    const auto [k0, k1] = span_[m];
                    const float * bank  = mel_.data() + (size_t) m * bins;
                    float         sum[S] = {};
                    for (int k = k0; k < k1; k++)
                        for (int j = 0; j < S; j++) sum[j] += bank[k] * power[(size_t) k * S + j];
                    for (int j = 0; j < held; j++) {
                        const float db                       = 10 * std::log10(std::max(sum[j], 1e-10f));
                        out[(size_t) (f0 + j) * mels_ + m] = (std::clamp(db, -80.0f, 40.0f) + 80) / 60 - 1;
                    }
                }
            }
        }, 128 / S);
    }

    void run(const Pictures & seen_, size_t first, size_t count, std::vector<std::vector<std::vector<float>>> & out) {
        const int     channels = mid_side ? 1 : 2, images = (int) count * 2 / channels;
        const float * pictures = seen_.data.data() + first * 2 * (size_t) seen_.frames * mels_;

        hsvc::Graph   g(dev_);
        ggml_tensor * x = g.input(pictures, GGML_TYPE_F32, mels_, seen_.frames, channels, images);
        for (int b = 0; b < 6; b++) {
            for (int c = 0; c < 2; c++) {
                const std::string at = "block." + std::to_string(b) + "." + std::to_string(c);
                x                    = ggml_conv_2d_direct(g.ctx, w_.get(at + ".weight"), x, 1, 1, 1, 1, 1, 1);
                x->op_params[7]      = 1;  // winograd on cuda
                x                    = ggml_relu(g.ctx, ggml_add(g.ctx, x, g.per_channel(w_.get(at + ".bias"))));
            }
            if (b < 5) x = ggml_pool_2d(g.ctx, x, GGML_OP_POOL_AVG, 2, 2, 2, 2, 0, 0);
        }
        x           = ggml_mean(g.ctx, x);
        const int T = (int) x->ne[1];
        x           = ggml_add(g.ctx, ggml_pool_2d(g.ctx, x, GGML_OP_POOL_MAX, 1, T, 1, T, 0, 0), ggml_pool_2d(g.ctx, x, GGML_OP_POOL_AVG, 1, T, 1, T, 0, 0));
        x           = ggml_reshape_2d(g.ctx, x, kWidth, images);

        auto head = [&](size_t h, ggml_tensor * in) {
            ggml_tensor * y = ggml_mul_mat(g.ctx, heads_[h].weight, in);
            ggml_prec_set_acc(y, GGML_PREC_F32);
            return ggml_add(g.ctx, y, heads_[h].bias);
        };
        std::vector<ggml_tensor *> outs;
        if (mid_side) outs = { head(0, x), head(1, x) };
        else outs = { head(2, ggml_relu(g.ctx, head(1, ggml_relu(g.ctx, head(0, x))))) };
        g.run(outs);

        std::vector<std::vector<float>> seen;
        for (ggml_tensor * t : outs) seen.push_back(hsvc::Graph::read(t));
        // with mid and side the pictures take turns, so each head only gets its own ones
        const size_t turns = outs.size();
        for (size_t i = 0; i < count; i++) {
            std::vector<std::vector<float>> vectors;
            for (size_t p = 0; p < turns; p++) {
                const size_t  wide = (size_t) outs[p]->ne[0];
                const float * at   = seen[p].data() + (i * turns + p) * wide;
                vectors.push_back(unit({ at, at + wide }));
            }
            out.push_back(std::move(vectors));
        }
    }

    hsvc::Weights                    w_;
    hsvc::Device &                   dev_;
    hsvc::PowerFft                   fft_;
    int                              hop_ = 0, mels_ = 0;
    std::vector<float>               window_, mel_;
    std::vector<std::pair<int, int>> span_;
    std::vector<Head>                heads_;
};

}  // namespace runo::studio
