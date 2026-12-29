#include <cmath>

#include "models/synth_graph.h"
#include "nn/ops.h"

namespace rvc::synth {

using namespace nn;

namespace {

// relative position attention with the windowed skew done through strided views
ggml_tensor * rel_attention(ggml_context * ctx, const WeightStore & w, const VoiceConfig & c, ggml_tensor * x, const std::string & p) {
    const int64_t ch = x->ne[0], t = x->ne[1], heads = c.n_heads, dk = ch / heads;
    const int win = c.window_size, r = 2 * win + 1;
    need(ch % heads == 0 && ggml_nelements(w.get(p + "emb_rel_k")) == dk * r && ggml_nelements(w.get(p + "emb_rel_v")) == dk * r, "attention");
    auto q = linear(ctx, x, w.get(p + "conv_q.weight"), w.get(p + "conv_q.bias"));
    auto k = linear(ctx, x, w.get(p + "conv_k.weight"), w.get(p + "conv_k.bias"));
    auto v = linear(ctx, x, w.get(p + "conv_v.weight"), w.get(p + "conv_v.bias"));
    need(q->ne[0] == ch && k->ne[0] == ch && v->ne[0] == ch, "attention");
    q = ggml_scale(ctx, q, 1.0f / std::sqrt(static_cast<float>(dk)));
    auto qh = ggml_permute(ctx, ggml_reshape_3d(ctx, q, dk, heads, t), 0, 2, 1, 3);
    auto kh = ggml_permute(ctx, ggml_reshape_3d(ctx, k, dk, heads, t), 0, 2, 1, 3);
    auto vt = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_3d(ctx, v, dk, heads, t), 1, 2, 0, 3));

    auto scores = mul_mat(ctx, kh, qh);
    auto rk = mul_mat(ctx, ggml_reshape_2d(ctx, w.get(p + "emb_rel_k"), dk, r), qh);
    auto padded = ggml_pad(ctx, rk, static_cast<int>(t), 0, 0, 0);
    int64_t width = r + t;
    auto rel = ggml_view_3d(ctx, padded, t, t, heads, (width - 1) * sizeof(float), padded->nb[2], win * sizeof(float));
    scores = add(ctx, scores, ggml_cont(ctx, rel));
    auto attn = ggml_soft_max(ctx, scores);

    auto out = mul_mat(ctx, vt, attn);
    auto pp = ggml_pad_ext(ctx, attn, win, win + 1, 0, 0, 0, 0, 0, 0);
    auto band = ggml_cont(ctx, ggml_view_3d(ctx, pp, r, t, heads, (width + 1) * sizeof(float), pp->nb[2], 0));
    auto ev = transpose(ctx, ggml_reshape_2d(ctx, w.get(p + "emb_rel_v"), dk, r));
    out = add(ctx, out, mul_mat(ctx, ev, band));
    out = ggml_reshape_2d(ctx, ggml_cont(ctx, ggml_permute(ctx, out, 0, 2, 1, 3)), ch, t);
    return linear(ctx, out, w.get(p + "conv_o.weight"), w.get(p + "conv_o.bias"));
}

ggml_tensor * ffn(ggml_context * ctx, const WeightStore & w, ggml_tensor * x, const std::string & p) {
    auto y = transpose(ctx, x);
    y = ggml_relu(ctx, conv1d_same(ctx, y, w.get(p + "conv_1.weight"), w.get(p + "conv_1.bias")));
    y = conv1d_same(ctx, y, w.get(p + "conv_2.weight"), w.get(p + "conv_2.bias"));
    return transpose(ctx, y);
}

}

EncoderOut text_encoder(ggml_context * ctx, const WeightStore & w, const VoiceConfig & c, ggml_tensor * phone, ggml_tensor * pitch) {
    auto x = linear(ctx, phone, w.get("enc_p.emb_phone.weight"), w.get("enc_p.emb_phone.bias"));
    if (pitch && w.has("enc_p.emb_pitch.weight")) x = add(ctx, x, rows(ctx, w.get("enc_p.emb_pitch.weight"), pitch));
    x = ggml_scale(ctx, x, std::sqrt(static_cast<float>(c.hidden_channels)));
    x = leaky_relu(ctx, x, 0.1f);
    for (int l = 0; l < c.n_layers; ++l) {
        std::string p = "enc_p.encoder.";
        auto y = rel_attention(ctx, w, c, x, text("{}attn_layers.{}.", p, l));
        x = layer_norm(ctx, add(ctx, x, y), w.get(text("{}norm_layers_1.{}.gamma", p, l)), w.get(text("{}norm_layers_1.{}.beta", p, l)), 1e-5f);
        y = ffn(ctx, w, x, text("{}ffn_layers.{}.", p, l));
        x = layer_norm(ctx, add(ctx, x, y), w.get(text("{}norm_layers_2.{}.gamma", p, l)), w.get(text("{}norm_layers_2.{}.beta", p, l)), 1e-5f);
    }
    auto stats = linear(ctx, x, w.get("enc_p.proj.weight"), w.get("enc_p.proj.bias"));
    int64_t inter = c.inter_channels, t = stats->ne[1];
    need(stats->ne[0] == 2 * inter, "encoder");
    EncoderOut out;
    out.m = ggml_cont(ctx, ggml_view_2d(ctx, stats, inter, t, stats->nb[1], 0));
    out.logs = ggml_cont(ctx, ggml_view_2d(ctx, stats, inter, t, stats->nb[1], inter * sizeof(float)));
    return out;
}

}
