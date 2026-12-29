
#include "models/synth_graph.h"
#include "nn/ops.h"

namespace rvc::synth {

using namespace nn;

namespace {

ggml_tensor * wavenet(ggml_context * ctx, const WeightStore & w, ggml_tensor * x, ggml_tensor * cond, const std::string & p, int layers) {
    int64_t hidden = x->ne[1];
    ggml_tensor * out = nullptr;
    for (int i = 0; i < layers; ++i) {
        auto xin = conv1d_same(ctx, x, w.get(text("{}in_layers.{}.weight", p, i)), w.get(text("{}in_layers.{}.bias", p, i)));
        need(!cond || (i + 1) * 2 * hidden <= ggml_nelements(cond), "speaker");
        if (cond) xin = add_channel_bias(ctx, xin, ggml_view_1d(ctx, cond, 2 * hidden, i * 2 * hidden * sizeof(float)));
        auto acts = mul(ctx, ggml_tanh(ctx, channels(ctx, xin, 0, hidden)), ggml_sigmoid(ctx, channels(ctx, xin, hidden, hidden)));
        auto rs = conv1d(ctx, acts, w.get(text("{}res_skip_layers.{}.weight", p, i)), w.get(text("{}res_skip_layers.{}.bias", p, i)));
        ggml_tensor * skip = rs;
        if (i < layers - 1) {
            x = add(ctx, x, channels(ctx, rs, 0, hidden));
            skip = channels(ctx, rs, hidden, hidden);
        }
        out = out ? add(ctx, out, skip) : ggml_cont(ctx, skip);
    }
    return out;
}

}

ggml_tensor * flow_reverse(ggml_context * ctx, const WeightStore & w, const VoiceConfig & c, ggml_tensor * z, ggml_tensor * g, ggml_tensor * flip) {
    const int n_flows = 4, wn_layers = 3;
    int64_t half = c.inter_channels / 2;
    for (int f = n_flows - 1; f >= 0; --f) {
        std::string p = text("flow.flows.{}.", 2 * f);
        z = rows(ctx, z, flip);
        auto x0 = channels(ctx, z, 0, half);
        auto x1 = channels(ctx, z, half, half);
        auto h = conv1d(ctx, x0, w.get(p + "pre.weight"), w.get(p + "pre.bias"));
        ggml_tensor * cond = nullptr;
        if (g && w.has(p + "enc.cond_layer.weight")) cond = linear(ctx, g, w.get(p + "enc.cond_layer.weight"), w.get(p + "enc.cond_layer.bias"));
        h = wavenet(ctx, w, h, cond, p + "enc.", wn_layers);
        auto m = conv1d(ctx, h, w.get(p + "post.weight"), w.get(p + "post.bias"));
        z = ggml_concat(ctx, ggml_cont(ctx, x0), (need(ggml_are_same_shape(x1, m), "flow"), ggml_sub(ctx, x1, m)), 1);
    }
    return z;
}

}
