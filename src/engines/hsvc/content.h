// spin v2, the hubert that hears what is sung without who sings it
#pragma once

#include "net.h"

#include <cmath>
#include <functional>

namespace hsvc {

struct Content {
    const Weights &  w;
    int              layers, hidden, heads, groups;
    std::vector<int> kernels, strides;

    explicit Content(const Weights & weights)
        : w(weights), layers(w.u32("content.layers")), hidden(w.u32("content.hidden")), heads(w.u32("content.heads")), groups(w.u32("content.pos_groups")),
          kernels(w.ints("content.kernels")), strides(w.ints("content.strides")) {}

    // 50 Hz features for a whole song, 15 s at a time with 2 s of context on each side
    std::vector<float> run(Device & dev, const std::vector<float> & wav, const std::function<void(double)> & step) const {
        constexpr int core = 750, context = 100;
        const int     total = wav.size() < 400 ? 0 : (int) ((wav.size() - 400) / 320) + 1;
        if (total == 0) throw std::runtime_error("the audio is too short");
        if (total <= core + 2 * context) return window(dev, wav.data(), wav.size(), total);
        std::vector<float> out;
        for (int s = 0; s < total; s += core) {
            const int                a = std::max(0, s - context), b = std::min(total, s + core + context), end = std::min(total, s + core);
            const std::vector<float> h = window(dev, wav.data() + (size_t) a * 320, (size_t) (b - 1 - a) * 320 + 400, b - a);
            out.insert(out.end(), h.begin() + (int64_t) (s - a) * hidden, h.begin() + (int64_t) (end - a) * hidden);
            step((double) end / total);
        }
        return out;
    }

    // stops after the given layer, project adds the 256 wide head that first generation rvc voices use
    std::vector<float> window(Device & dev, const float * wav, size_t samples, int frames, int depth = 0, bool project = false) const {
        Graph          g(dev);
        ggml_context * c   = g.ctx;
        auto           lin = [&](ggml_tensor * x, const std::string & n) { return g.linear(x, w.get("content." + n + ".weight"), w.get("content." + n + ".bias")); };
        auto           ln  = [&](ggml_tensor * x, const std::string & n) { return g.norm(x, w.get("content." + n + ".weight"), w.get("content." + n + ".bias"), 1e-5f); };
        auto           conv = [&](ggml_tensor * x, ggml_tensor * k, int stride, int pad, ggml_type type) {
            ggml_tensor * im = ggml_im2col(c, k, x, stride, 0, pad, 0, 1, 0, false, type);
            return ggml_mul_mat(c, ggml_reshape_2d(c, im, im->ne[0], im->ne[1]), ggml_reshape_2d(c, k, k->ne[0] * k->ne[1], k->ne[2]));
        };
        ggml_tensor * x = g.input(wav, GGML_TYPE_F32, (int64_t) samples);
        for (size_t i = 0; i < kernels.size(); i++) {
            x = conv(x, w.get("content.conv." + std::to_string(i) + ".weight"), strides[i], 0, i == 0 ? GGML_TYPE_F32 : GGML_TYPE_F16);
            if (i == 0) {
                ggml_tensor * nw = w.get("content.conv_norm.weight"), * nb = w.get("content.conv_norm.bias");
                x = g.norm(x, ggml_reshape_2d(c, nw, 1, nw->ne[0]), ggml_reshape_2d(c, nb, 1, nb->ne[0]), 1e-5f);
            }
            x = ggml_gelu_erf(c, x);
        }
        if (x->ne[0] != frames) throw std::runtime_error("the content model returned the wrong length");
        ggml_tensor * h     = lin(ln(g.swap(x), "feat_norm"), "proj");
        ggml_tensor * wide  = g.swap(h);
        ggml_tensor * k     = w.get("content.pos.weight");
        ggml_tensor * pos   = nullptr;
        const int     size  = hidden / groups;
        for (int i = 0; i < groups; i++) {
            ggml_tensor * part = ggml_view_2d(c, wide, wide->ne[0], size, wide->nb[1], (size_t) i * size * wide->nb[1]);
            ggml_tensor * kern = ggml_view_3d(c, k, k->ne[0], k->ne[1], size, k->nb[1], k->nb[2], (size_t) i * size * k->nb[2]);
            ggml_tensor * y    = conv(part, kern, 1, (int) k->ne[0] / 2, GGML_TYPE_F16);
            pos                = pos ? ggml_concat(c, pos, y, 1) : y;
        }
        // the even kernel makes one frame too many
        pos = g.swap(ggml_cont(c, ggml_view_2d(c, pos, frames, hidden, pos->nb[1], 0)));
        h   = ln(ggml_add(c, h, ggml_gelu_erf(c, ggml_add(c, pos, w.get("content.pos.bias")))), "norm");
        const int d = hidden / heads;
        for (int i = 0; i < (depth > 0 ? std::min(depth, layers) : layers); i++) {
            const std::string p = "layer." + std::to_string(i) + ".";
            ggml_tensor *     q = ggml_permute(c, ggml_reshape_3d(c, lin(h, p + "q"), d, heads, frames), 0, 2, 1, 3);
            ggml_tensor *     e = ggml_permute(c, ggml_reshape_3d(c, lin(h, p + "k"), d, heads, frames), 0, 2, 1, 3);
            ggml_tensor *     v = ggml_cont(c, ggml_permute(c, ggml_reshape_3d(c, lin(h, p + "v"), d, heads, frames), 1, 2, 0, 3));
            ggml_tensor *     a = ggml_soft_max_ext(c, ggml_mul_mat(c, e, q), nullptr, 1.0f / std::sqrt((float) d), 0.0f);
            a                   = ggml_cont_2d(c, ggml_permute(c, ggml_mul_mat(c, v, a), 0, 2, 1, 3), hidden, frames);
            h                   = ln(ggml_add(c, h, lin(a, p + "o")), p + "attn_norm");
            h                   = ln(ggml_add(c, h, lin(ggml_gelu_erf(c, lin(h, p + "up")), p + "down")), p + "ffn_norm");
        }
        if (project) h = lin(h, "final");
        g.run({ h });
        return Graph::read(h);
    }
};

}  // namespace hsvc
