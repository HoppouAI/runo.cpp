
#include "models/synth_graph.h"
#include "nn/ops.h"

namespace rvc::synth {

using namespace nn;

ggml_tensor * resblock(ggml_context * ctx, const WeightStore & w, ggml_tensor * x, const std::vector<int> & dilations, const std::string & conv1,
                       const std::string & conv2, float slope) {
    for (size_t j = 0; j < dilations.size(); ++j) {
        auto xt = leaky_relu(ctx, x, slope);
        auto c1 = text(conv1, j);
        xt = conv1d_same(ctx, xt, w.get(c1 + ".weight"), w.get(c1 + ".bias"), dilations[j]);
        if (!conv2.empty()) {
            auto c2 = text(conv2, j);
            xt = conv1d_same(ctx, leaky_relu(ctx, xt, slope), w.get(c2 + ".weight"), w.get(c2 + ".bias"));
        }
        x = add(ctx, xt, x);
    }
    return x;
}

ggml_tensor * nsf_decoder(ggml_context * ctx, const WeightStore & w, const VoiceConfig & c, ggml_tensor * z, ggml_tensor * har, ggml_tensor * g) {
    auto x = conv1d_same(ctx, z, w.get("dec.conv_pre.weight"), w.get("dec.conv_pre.bias"));
    if (g && w.has("dec.cond.weight")) x = add_channel_bias(ctx, x, linear(ctx, g, w.get("dec.cond.weight"), w.get("dec.cond.bias")));
    size_t stages = c.upsample_rates.size(), nk = c.resblock_kernel_sizes.size();
    const bool mrf = w.has("dec.upsamples.0.weight");
    for (size_t i = 0; i < stages; ++i) {
        int u = c.upsample_rates[i], k = c.upsample_kernel_sizes[i];
        int pad = u % 2 == 0 ? (k - u) / 2 : u / 2 + u % 2;
        need(k >= u && w.get(text("dec.{}.{}.weight", mrf ? "upsamples" : "ups", i))->ne[0] == k, "upsample");
        x = leaky_relu(ctx, x, 0.1f);
        x = conv_transpose1d(ctx, x, w.get(text("dec.{}.{}.weight", mrf ? "upsamples" : "ups", i)),
                             w.get(text("dec.{}.{}.bias", mrf ? "upsamples" : "ups", i)), u, pad, u % 2);
        if (har) {
            int stride = 1;
            for (size_t j = i + 1; j < stages; ++j) stride *= c.upsample_rates[j];
            int kernel = stride == 1 ? 1 : stride * 2 - stride % 2;
            int npad = stride == 1 ? 0 : (kernel - stride) / 2;
            auto noise = conv1d(ctx, har, w.get(text("dec.noise_convs.{}.weight", i)), w.get(text("dec.noise_convs.{}.bias", i)), stride, npad);
            x = add(ctx, x, noise);
        }
        ggml_tensor * xs = nullptr;
        for (size_t j = 0; j < nk; ++j) {
            ggml_tensor * r;
            if (mrf) {
                auto p = text("dec.mrfs.{}.{}.layers.", i, j);
                r = resblock(ctx, w, x, c.resblock_dilations[j], p + "{}.conv1", p + "{}.conv2", 0.1f);
            } else {
                auto p = text("dec.resblocks.{}.", i * nk + j);
                bool type2 = w.has(p + "convs.0.weight");
                r = resblock(ctx, w, x, c.resblock_dilations[j], p + (type2 ? "convs.{}" : "convs1.{}"), type2 ? "" : p + "convs2.{}", 0.1f);
            }
            xs = xs ? add(ctx, xs, r) : r;
        }
        x = ggml_scale(ctx, xs, 1.0f / static_cast<float>(nk));
    }
    x = leaky_relu(ctx, x, 0.01f);
    x = conv1d_same(ctx, x, w.get("dec.conv_post.weight"), w.find("dec.conv_post.bias"));
    return ggml_tanh(ctx, x);
}

}
