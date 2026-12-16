#include "sheetsage/encoder.h"

#include "common/log.h"

#include <algorithm>
#include <cmath>

namespace yue2::sheetsage {

Encoder::Encoder(const Model & model) : model_(model), hp_(model.hparams()), runner_(6144) {}

struct ggml_tensor * Encoder::norm(struct ggml_context * ctx, struct ggml_tensor * x, const NormW & w, float eps) {
    return ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, x, eps), w.w), w.b);
}

struct ggml_tensor * Encoder::linear(struct ggml_context * ctx, struct ggml_tensor * x, const LinearW & w) {
    struct ggml_tensor * y = ggml_mul_mat(ctx, w.w, x);
    return w.b ? ggml_add(ctx, y, w.b) : y;
}

// x [C, T] -> same padding depthwise correlation -> [C, T]
struct ggml_tensor * Encoder::depthwise(struct ggml_context * ctx, struct ggml_tensor * x, struct ggml_tensor * taps, int kernel) {
    const int            half = (kernel - 1) / 2;
    struct ggml_tensor * xt   = ggml_cont(ctx, ggml_transpose(ctx, x));
    xt                        = ggml_pad_ext(ctx, xt, half, half, 0, 0, 0, 0, 0, 0);
    xt                        = ggml_reshape_3d(ctx, xt, xt->ne[0], xt->ne[1], 1);
    struct ggml_tensor * c    = ggml_reshape_2d(ctx, taps, kernel, x->ne[0]);
    struct ggml_tensor * y    = ggml_ssm_conv(ctx, xt, c);
    return ggml_reshape_2d(ctx, y, y->ne[0], y->ne[1]);
}

struct ggml_tensor * Encoder::convnext(struct ggml_context * ctx, struct ggml_tensor * x, const ConvNextLayer & l) {
    struct ggml_tensor * h = ggml_add(ctx, depthwise(ctx, x, l.dw_w, 7), l.dw_b);
    h                      = norm(ctx, h, l.norm, hp_.sub_eps);
    h                      = ggml_gelu_erf(ctx, linear(ctx, h, l.fc1));
    // global response norm: per channel L2 over time, divided by the mean over channels
    struct ggml_tensor * ht  = ggml_cont(ctx, ggml_transpose(ctx, h));
    struct ggml_tensor * mag = ggml_sqrt(ctx, ggml_sum_rows(ctx, ggml_sqr(ctx, ht)));
    mag                      = ggml_reshape_1d(ctx, mag, h->ne[0]);
    struct ggml_tensor * den = ggml_scale_bias(ctx, ggml_mean(ctx, mag), 1.0f, 1e-6f);
    struct ggml_tensor * nx  = ggml_mul(ctx, h, ggml_div(ctx, mag, den));
    h                        = ggml_add(ctx, ggml_add(ctx, ggml_mul(ctx, nx, l.grn_w), l.grn_b), h);
    h                        = linear(ctx, h, l.fc2);
    return ggml_add(ctx, x, h);
}

// x [D, H, T] -> x * cos + rotate_half(x) * sin, tables are [D, 1, T]
struct ggml_tensor * Encoder::rotate(struct ggml_context * ctx, struct ggml_tensor * x, const Rotary & rot) {
    const int64_t        half = x->ne[0] / 2;
    struct ggml_tensor * lo   = ggml_cont(ctx, ggml_view_3d(ctx, x, half, x->ne[1], x->ne[2], x->nb[1], x->nb[2], 0));
    struct ggml_tensor * hi   = ggml_cont(ctx, ggml_view_3d(ctx, x, half, x->ne[1], x->ne[2], x->nb[1], x->nb[2], half * x->nb[0]));
    struct ggml_tensor * rh   = ggml_concat(ctx, ggml_neg(ctx, hi), lo, 0);
    return ggml_add(ctx, ggml_mul(ctx, x, rot.cos), ggml_mul(ctx, rh, rot.sin));
}

struct ggml_tensor * Encoder::conformer(struct ggml_context * ctx, struct ggml_tensor * x, const ConformerLayer & l, const Rotary & rot) {
    const int C  = hp_.enc_embd;
    const int H  = hp_.enc_heads;
    const int D  = C / H;
    const int T  = (int) x->ne[1];

    struct ggml_tensor * h = linear(ctx, ggml_gelu_erf(ctx, linear(ctx, norm(ctx, x, l.ffn1_norm, hp_.enc_eps), l.ffn1_up)), l.ffn1_down);
    x                      = ggml_add(ctx, x, ggml_scale(ctx, h, 0.5f));

    h                      = norm(ctx, x, l.attn_norm, hp_.enc_eps);
    struct ggml_tensor * q = ggml_reshape_3d(ctx, linear(ctx, h, l.wq), D, H, T);
    struct ggml_tensor * k = ggml_reshape_3d(ctx, linear(ctx, h, l.wk), D, H, T);
    struct ggml_tensor * v = ggml_reshape_3d(ctx, linear(ctx, h, l.wv), D, H, T);
    q = rotate(ctx, q, rot);
    k = rotate(ctx, k, rot);
    q = ggml_permute(ctx, q, 0, 2, 1, 3);
    k = ggml_cont(ctx, ggml_permute(ctx, k, 0, 2, 1, 3));
    v = ggml_cont(ctx, ggml_permute(ctx, v, 0, 2, 1, 3));
    struct ggml_tensor * a = ggml_flash_attn_ext(ctx, q, k, v, rot.mask, 1.0f / sqrtf((float) D), 0.0f, 0.0f);
    ggml_flash_attn_ext_set_prec(a, GGML_PREC_F32);
    a = ggml_reshape_2d(ctx, a, C, T);
    x = ggml_add(ctx, x, linear(ctx, a, l.wo));

    // convolution module: pointwise GLU, depthwise k31, layer norm, gelu, pointwise
    h                       = norm(ctx, x, l.conv_norm, hp_.enc_eps);
    struct ggml_tensor * wa = ggml_view_2d(ctx, l.conv_pw1, C, C, l.conv_pw1->nb[1], 0);
    struct ggml_tensor * wb = ggml_view_2d(ctx, l.conv_pw1, C, C, l.conv_pw1->nb[1], (size_t) C * l.conv_pw1->nb[1]);
    struct ggml_tensor * g  = ggml_mul(ctx, ggml_mul_mat(ctx, wa, h), ggml_sigmoid(ctx, ggml_mul_mat(ctx, wb, h)));
    g                       = depthwise(ctx, g, l.conv_dw, hp_.conv_kernel);
    g                       = ggml_gelu_erf(ctx, norm(ctx, g, l.conv_dw_norm, hp_.enc_eps));
    x                       = ggml_add(ctx, x, ggml_mul_mat(ctx, l.conv_pw2, g));

    h = linear(ctx, ggml_gelu_erf(ctx, linear(ctx, norm(ctx, x, l.ffn2_norm, hp_.enc_eps), l.ffn2_up)), l.ffn2_down);
    x = ggml_add(ctx, x, ggml_scale(ctx, h, 0.5f));
    return norm(ctx, x, l.final_norm, hp_.enc_eps);
}

struct ggml_tensor * Encoder::subsample(struct ggml_context * ctx, struct ggml_tensor * x) {
    for (size_t b = 0; b < model_.sub.size(); b++) {
        const SubBlock & blk = model_.sub[b];
        if (blk.resample_w) {
            x = norm(ctx, x, blk.resample_norm, hp_.sub_eps);
            // the stride 2 conv drops an odd last frame
            if (x->ne[1] % 2) x = ggml_view_2d(ctx, x, x->ne[0], x->ne[1] - 1, x->nb[1], 0);
            x = ggml_reshape_2d(ctx, x, x->ne[0] * 2, x->ne[1] / 2);
            x = ggml_add(ctx, ggml_mul_mat(ctx, blk.resample_w, x), blk.resample_b);
        }
        for (const ConvNextLayer & l : blk.layers) {
            x = convnext(ctx, x, l);
        }
    }
    return x;
}

Encoder::Rotary Encoder::rotary_inputs(struct ggml_context * ctx, int T) {
    const int D = hp_.enc_embd / hp_.enc_heads;
    Rotary    rot;
    rot.cos = graph_input(ctx, ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, 1, T), "rope_cos");
    rot.sin = graph_input(ctx, ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, 1, T), "rope_sin");
    return rot;
}

// mert2 and sheetsage2 were trained with angles from a bf16 einsum, exact angles wreck the beats
void Encoder::set_bf16_rotary(const Rotary & rot, int T) {
    const int D    = (int) rot.cos->ne[0];
    const int half = D / 2;
    auto      bf   = [](float v) { return ggml_bf16_to_fp32(ggml_fp32_to_bf16(v)); };
    std::vector<float> inv((size_t) half);
    for (int i = 0; i < half; i++) {
        inv[(size_t) i] = bf(1.0f / std::pow(hp_.rope_base, (float) (2 * i) / (float) D));
    }
    std::vector<float> c((size_t) D * T), s((size_t) D * T);
    for (int t = 0; t < T; t++) {
        const float p = bf((float) t);
        for (int i = 0; i < half; i++) {
            const float a  = bf(p * inv[(size_t) i]);
            const float cv = bf(std::cos(a)), sv = bf(std::sin(a));
            c[(size_t) t * D + i] = c[(size_t) t * D + i + half] = cv;
            s[(size_t) t * D + i] = s[(size_t) t * D + i + half] = sv;
        }
    }
    tensor_set(rot.cos, c.data(), c.size() * sizeof(float));
    tensor_set(rot.sin, s.data(), s.size() * sizeof(float));
}

bool Encoder::hidden(const std::vector<float> & mel, int n_frames, std::vector<float> & out, int * n_out, std::string * err) {
    struct ggml_context * ctx = runner_.begin();
    struct ggml_cgraph *  gf  = runner_.new_graph();

    struct ggml_tensor * inp = graph_input(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hp_.n_mels, n_frames), "mel");
    struct ggml_tensor * x   = subsample(ctx, inp);
    const int            T   = (int) x->ne[1];
    Rotary               rot = rotary_inputs(ctx, T);
    if (hp_.enc_causal) rot.mask = graph_input(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F16, T, T), "causal_mask");
    for (const ConformerLayer & l : model_.enc) {
        x = conformer(ctx, x, l, rot);
    }
    x = graph_output(x, "hidden");
    ggml_build_forward_expand(gf, x);
    if (!runner_.alloc(gf)) {
        if (err) *err = "failed to allocate the MERT encoder graph";
        return false;
    }
    tensor_set(inp, mel.data(), mel.size() * sizeof(float));
    set_bf16_rotary(rot, T);
    if (rot.mask) {
        std::vector<ggml_fp16_t> mask((size_t) T * T, ggml_fp32_to_fp16(-INFINITY));
        const ggml_fp16_t        zero = ggml_fp32_to_fp16(0.0f);
        for (int i = 0; i < T; i++) {
            std::fill(mask.begin() + (std::ptrdiff_t) i * T, mask.begin() + (std::ptrdiff_t) i * T + i + 1, zero);
        }
        tensor_set(rot.mask, mask.data(), mask.size() * sizeof(ggml_fp16_t));
    }
    if (!runner_.compute(gf)) {
        if (err) *err = "MERT encoder compute failed";
        return false;
    }
    *n_out = T;
    out.resize((size_t) T * hp_.enc_embd);
    tensor_get(x, out.data(), out.size() * sizeof(float));
    return true;
}

bool Encoder::encode(const std::vector<float> & mel, int n_frames, std::vector<float> & memory, int * n_memory, std::string * err,
                     std::vector<std::vector<float>> * features) {
    struct ggml_context * ctx = runner_.begin();
    struct ggml_cgraph *  gf  = runner_.new_graph();

    struct ggml_tensor * inp = graph_input(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hp_.n_mels, n_frames), "mel");
    struct ggml_tensor * x   = subsample(ctx, inp);
    const int T = (int) x->ne[1];
    const Rotary         rot     = rotary_inputs(ctx, T);
    struct ggml_tensor * weights = ggml_soft_max(ctx, model_.layer_weight);
    struct ggml_tensor * mixed   = ggml_mul(ctx, x, ggml_view_1d(ctx, weights, 1, 0));
    // every refined head reads its own mixes of the same 25 states
    const size_t                                   n_states = model_.enc.size() + 1;
    std::vector<std::vector<struct ggml_tensor *>> sums(features ? model_.heads.size() : 0);
    auto                                           mix_in = [&](size_t state) {
        for (size_t h = 0; h < sums.size(); h++) {
            const FrameHead & head = model_.heads[h];
            sums[h].resize((size_t) head.mixes, nullptr);
            for (size_t k = 0; k < sums[h].size(); k++) {
                struct ggml_tensor * part = ggml_mul(ctx, x, ggml_view_1d(ctx, head.mix, 1, (k * n_states + state) * sizeof(float)));
                sums[h][k]                = sums[h][k] ? ggml_add(ctx, sums[h][k], part) : part;
            }
        }
    };
    mix_in(0);
    for (size_t l = 0; l < model_.enc.size(); l++) {
        x     = conformer(ctx, x, model_.enc[l], rot);
        mixed = ggml_add(ctx, mixed, ggml_mul(ctx, x, ggml_view_1d(ctx, weights, 1, (l + 1) * sizeof(float))));
        mix_in(l + 1);
    }
    struct ggml_tensor * out = graph_output(linear(ctx, mixed, model_.enc_proj), "memory");
    ggml_build_forward_expand(gf, out);
    std::vector<struct ggml_tensor *> head_out;
    for (size_t h = 0; h < sums.size(); h++) {
        const FrameHead &    head = model_.heads[h];
        struct ggml_tensor * cat  = nullptr;
        for (struct ggml_tensor * sum : sums[h]) {
            struct ggml_tensor * normed = ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, sum, 1e-5f), head.norm_w), head.norm_b);
            cat                         = cat ? ggml_concat(ctx, cat, normed, 0) : normed;
        }
        head_out.push_back(graph_output(ggml_gelu_erf(ctx, ggml_add(ctx, ggml_mul_mat(ctx, head.inp_w, cat), head.inp_b)), head.name.c_str()));
        ggml_build_forward_expand(gf, head_out.back());
    }
    if (!runner_.alloc(gf)) {
        if (err) *err = "failed to allocate the sheetsage encoder graph";
        return false;
    }
    tensor_set(inp, mel.data(), mel.size() * sizeof(float));
    set_bf16_rotary(rot, T);
    if (!runner_.compute(gf)) {
        if (err) *err = "sheetsage encoder compute failed";
        return false;
    }
    *n_memory = T;
    memory.resize((size_t) T * hp_.dec_embd);
    tensor_get(out, memory.data(), memory.size() * sizeof(float));
    if (features) features->assign(head_out.size(), {});
    for (size_t h = 0; h < head_out.size(); h++) {
        (*features)[h].resize((size_t) T * model_.heads[h].hidden);
        tensor_get(head_out[h], (*features)[h].data(), (*features)[h].size() * sizeof(float));
    }
    return true;
}

}  // namespace yue2::sheetsage
