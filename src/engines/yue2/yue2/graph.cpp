#include "yue2/graph.h"

#include "common/log.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace yue2 {

constexpr int kv_pad = 256;

int MotGraph::max_nodes(const MotHparams & hp, int n_seq) {
    return hp.n_layer * (48 + 16 * n_seq + 80 * max_sliders) + 128;
}

struct ggml_tensor * MotGraph::slider_delta(struct ggml_context * ctx, const Slider & s, const SliderGroup & g, float strength, struct ggml_tensor * x) {
    auto mlp = [&](struct ggml_tensor * const * w, struct ggml_tensor * const * b, struct ggml_tensor * h) {
        for (int i = 0; i < 4; i++) {
            h = ggml_add(ctx, ggml_mul_mat(ctx, w[i], h), b[i]);
            if (i < 3) h = ggml_leaky_relu(ctx, h, 0.2f, false);
        }
        return h;
    };
    const int64_t        n = x->ne[1];
    struct ggml_tensor * f = ggml_mul_mat(ctx, g.down, x);
    if (s.particle()) {
        const int64_t        zdim = s.particles->ne[0];
        struct ggml_tensor * q    = ggml_reshape_2d(ctx, mlp(g.router_w, g.router_b, f), zdim, g.branches * n);
        struct ggml_tensor * w    = ggml_soft_max_ext(ctx, ggml_mul_mat(ctx, s.particles, q), nullptr, 1.0f / sqrtf((float) zdim), 0.0f);
        struct ggml_tensor * z    = ggml_reshape_2d(ctx, ggml_mul_mat(ctx, s.particles_t, w), zdim * g.branches, n);
        f                         = mlp(g.net_w, g.net_b, ggml_concat(ctx, f, z, 0));
    }
    return ggml_scale(ctx, ggml_mul_mat(ctx, g.up, f), strength * s.scale());
}

MotGraph::MotGraph(const MotModel & model) : model_(model), hp_(model.hparams()), runner_(max_nodes(model.hparams(), 16), true) {}

struct ggml_tensor * MotGraph::rms(struct ggml_context * ctx, struct ggml_tensor * x, struct ggml_tensor * w) {
    return ggml_mul(ctx, ggml_rms_norm(ctx, x, hp_.rms_eps), w);
}

struct ggml_tensor * MotGraph::rope(struct ggml_context * ctx, struct ggml_tensor * x, struct ggml_tensor * pos) {
    return ggml_rope_ext(ctx, x, pos, nullptr, hp_.head_dim, GGML_ROPE_TYPE_NEOX, 0, hp_.rope_base, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
}

struct ggml_tensor * MotGraph::ffn(struct ggml_context * ctx, const MotPath & p, struct ggml_tensor * cur) {
    struct ggml_tensor * gate = ggml_mul_mat(ctx, p.ffn_gate, cur);
    struct ggml_tensor * up   = ggml_mul_mat(ctx, p.ffn_up, cur);
    return ggml_mul_mat(ctx, p.ffn_down, ggml_swiglu_split(ctx, gate, up));
}

struct ggml_tensor * MotGraph::attention(struct ggml_context * ctx, const MotPath & p, struct ggml_tensor * cur, struct ggml_tensor * pos,
                                         const std::vector<MotSeq> & seqs, int n_tokens, int layer,
                                         const std::vector<struct ggml_tensor *> & masks, const std::vector<int> & kv_lens,
                                         struct ggml_tensor * rows, struct ggml_cgraph * gf, const std::vector<ActiveSlider> * sliders) {
    const int hd      = hp_.head_dim;
    const int n_total = (int) cur->ne[1];
    struct ggml_tensor * lq = ggml_mul_mat(ctx, p.wq, cur);
    struct ggml_tensor * lk = ggml_mul_mat(ctx, p.wk, cur);
    struct ggml_tensor * lv = ggml_mul_mat(ctx, p.wv, cur);
    if (sliders) {
        const size_t nq = (size_t) hp_.n_head * hd, nkv = (size_t) hp_.n_embd_kv();
        for (const ActiveSlider & a : *sliders) {
            const int sl = hp_.slider_layer(layer, (int) a.slider->layers().size());
            if (sl < 0) continue;
            struct ggml_tensor * d  = slider_delta(ctx, *a.slider, a.slider->layers()[(size_t) sl].qkv, a.strength, cur);
            const size_t         es = ggml_element_size(d);
            lq = ggml_add(ctx, lq, ggml_view_2d(ctx, d, (int64_t) nq, n_total, d->nb[1], 0));
            lk = ggml_add(ctx, lk, ggml_view_2d(ctx, d, (int64_t) nkv, n_total, d->nb[1], nq * es));
            lv = ggml_add(ctx, lv, ggml_view_2d(ctx, d, (int64_t) nkv, n_total, d->nb[1], (nq + nkv) * es));
        }
    }
    struct ggml_tensor * q = ggml_reshape_3d(ctx, lq, hd, hp_.n_head, n_total);
    struct ggml_tensor * k = ggml_reshape_3d(ctx, lk, hd, hp_.n_head_kv, n_total);
    struct ggml_tensor * v = ggml_reshape_3d(ctx, lv, hd, hp_.n_head_kv, n_total);
    q = rope(ctx, rms(ctx, q, p.q_norm), pos);
    k = rope(ctx, rms(ctx, k, p.k_norm), pos);

    struct ggml_tensor * out = nullptr;
    for (size_t s = 0; s < seqs.size(); s++) {
        const KvCache &      cache = *seqs[s].cache;
        const int            n_kv  = kv_lens[s];
        size_t               row   = ggml_row_size(cache.type(), hd);

        // rows written through an index tensor and a padded kv length keep decode graphs identical step to step, so cuda graphs replay
        struct ggml_tensor * k_s = ggml_view_2d(ctx, k, hp_.n_embd_kv(), n_tokens, k->nb[2], s * n_tokens * k->nb[2]);
        struct ggml_tensor * v_s = ggml_view_2d(ctx, v, hp_.n_embd_kv(), n_tokens, v->nb[2], s * n_tokens * v->nb[2]);
        struct ggml_tensor * idx = ggml_view_1d(ctx, rows, n_tokens, (size_t) s * n_tokens * rows->nb[0]);
        struct ggml_tensor * ck  = ggml_set_rows(ctx, cache.k(layer), k_s, idx);
        struct ggml_tensor * cv  = ggml_set_rows(ctx, cache.v(layer), v_s, idx);
        ggml_build_forward_expand(gf, ck);
        ggml_build_forward_expand(gf, cv);

        struct ggml_tensor * K   = ggml_view_3d(ctx, ck, hd, n_kv, hp_.n_head_kv, ck->nb[1], row, 0);
        struct ggml_tensor * V   = ggml_view_3d(ctx, cv, hd, n_kv, hp_.n_head_kv, cv->nb[1], row, 0);
        struct ggml_tensor * q_s = ggml_view_3d(ctx, q, hd, hp_.n_head, n_tokens, q->nb[1], q->nb[2], s * n_tokens * q->nb[2]);
        q_s                      = ggml_permute(ctx, q_s, 0, 2, 1, 3);
        struct ggml_tensor * a   = ggml_flash_attn_ext(ctx, q_s, K, V, masks[s], 1.0f / sqrtf((float) hd), 0.0f, 0.0f);
        ggml_flash_attn_ext_set_prec(a, GGML_PREC_F32);
        a   = ggml_reshape_2d(ctx, a, hp_.n_head * hd, n_tokens);
        out = out ? ggml_concat(ctx, out, a, 1) : a;
    }
    struct ggml_tensor * o = ggml_mul_mat(ctx, p.wo, out);
    if (sliders) {
        for (const ActiveSlider & a : *sliders) {
            const int sl = hp_.slider_layer(layer, (int) a.slider->layers().size());
            if (sl >= 0) o = ggml_add(ctx, o, slider_delta(ctx, *a.slider, a.slider->layers()[(size_t) sl].o, a.strength, out));
        }
    }
    return o;
}

bool MotGraph::forward_ar(const std::vector<MotSeq> & seqs, const int32_t * tokens, int n_tokens, std::vector<float> * logits, int vocab_first,
                          int vocab_count, const std::vector<ActiveSlider> * sliders) {
    if (sliders && sliders->empty()) sliders = nullptr;
    const int n_seq   = (int) seqs.size();
    const int n_total = n_seq * n_tokens;
    if (vocab_count <= 0 || vocab_first < 0 || vocab_first + vocab_count > hp_.n_vocab) {
        vocab_first = 0;
        vocab_count = hp_.n_vocab;
    }
    std::vector<int> kv_lens((size_t) n_seq);
    for (int s = 0; s < n_seq; s++) {
        const MotSeq & seq = seqs[(size_t) s];
        int            n   = seq.n_past + n_tokens;
        if (n_tokens == 1) {
            n = std::min(seq.cache->size(), (n + kv_pad - 1) / kv_pad * kv_pad);
        }
        kv_lens[(size_t) s] = n;
    }
    // the cache tensors change when a cache grows, so they are part of the key along with the lengths
    std::vector<const void *> key;
    if (n_tokens == 1) {
        key = { (const void *) (intptr_t) vocab_first, (const void *) (intptr_t) vocab_count, (const void *) (intptr_t) (logits != nullptr) };
        for (int s = 0; s < n_seq; s++) {
            key.push_back(seqs[(size_t) s].cache->k(0));
            key.push_back((const void *) (intptr_t) kv_lens[(size_t) s]);
        }
        if (sliders) {
            for (const ActiveSlider & a : *sliders) {
                uint32_t bits = 0;
                memcpy(&bits, &a.strength, sizeof(bits));
                key.push_back(a.slider);
                key.push_back((const void *) (intptr_t) bits);
            }
        }
    }
    const bool reuse = n_tokens == 1 && decode_.gf && decode_.key == key;

    struct ggml_cgraph *              gf         = decode_.gf;
    struct ggml_tensor *              inp_tokens = decode_.tokens;
    struct ggml_tensor *              inp_pos    = decode_.pos;
    struct ggml_tensor *              inp_rows   = decode_.rows;
    struct ggml_tensor *              inp_last   = decode_.last;
    struct ggml_tensor *              out        = decode_.out;
    std::vector<struct ggml_tensor *> masks      = decode_.masks;
    if (!reuse) {
        decode_.gf                = nullptr;
        struct ggml_context * ctx = runner_.begin();
        gf                        = runner_.new_graph();
        inp_tokens                = graph_input(ctx, ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_total), "tokens");
        inp_pos                   = graph_input(ctx, ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_total), "pos");
        inp_rows                  = graph_input(ctx, ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_total), "rows");
        masks.assign((size_t) n_seq, nullptr);
        for (int s = 0; s < n_seq; s++) {
            masks[(size_t) s] = graph_input(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F16, kv_lens[(size_t) s], n_tokens), "mask");
        }
        struct ggml_tensor * cur = ggml_get_rows(ctx, model_.token_embd, inp_tokens);
        for (int l = 0; l < hp_.n_layer; l++) {
            const MotPath &      p = model_.layers()[(size_t) l].ar;
            struct ggml_tensor * h = attention(ctx, p, rms(ctx, cur, p.attn_norm), inp_pos, seqs, n_tokens, l, masks, kv_lens, inp_rows, gf, sliders);
            cur                    = ggml_add(ctx, cur, h);
            cur                    = ggml_add(ctx, cur, ffn(ctx, p, rms(ctx, cur, p.ffn_norm)));
        }
        inp_last = nullptr;
        out      = nullptr;
        if (logits) {
            inp_last                  = graph_input(ctx, ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_seq), "last");
            struct ggml_tensor * last = rms(ctx, ggml_get_rows(ctx, cur, inp_last), model_.output_norm);
            // the head is ~20% of a decode step, only the rows the sampler can pick get computed
            struct ggml_tensor * head = model_.output;
            if (vocab_count != hp_.n_vocab) {
                head = ggml_view_2d(ctx, head, head->ne[0], vocab_count, head->nb[1], (size_t) vocab_first * head->nb[1]);
            }
            out = graph_output(ggml_mul_mat(ctx, head, last), "logits");
            ggml_build_forward_expand(gf, out);
        }
        if (!runner_.alloc(gf)) {
            return false;
        }
        if (n_tokens == 1) {
            decode_ = Decode{ gf, key, inp_tokens, inp_pos, inp_rows, inp_last, out, masks };
        }
    }
    runner_.set_input(inp_tokens, tokens, (size_t) n_total * sizeof(int32_t));
    std::vector<int32_t> pos((size_t) n_total);
    std::vector<int32_t> last((size_t) n_seq);
    for (int s = 0; s < n_seq; s++) {
        for (int j = 0; j < n_tokens; j++) {
            pos[(size_t) (s * n_tokens + j)] = seqs[(size_t) s].n_past + j;
        }
        last[(size_t) s] = (s + 1) * n_tokens - 1;
    }
    runner_.set_input(inp_pos, pos.data(), pos.size() * sizeof(int32_t));
    std::vector<int64_t> rows(pos.begin(), pos.end());
    runner_.set_input(inp_rows, rows.data(), rows.size() * sizeof(int64_t));
    if (inp_last) {
        runner_.set_input(inp_last, last.data(), last.size() * sizeof(int32_t));
    }
    {
        std::vector<ggml_fp16_t> mask;
        const ggml_fp16_t        zero = ggml_fp32_to_fp16(0.0f);
        const ggml_fp16_t        ninf = ggml_fp32_to_fp16(-INFINITY);
        for (int s = 0; s < n_seq; s++) {
            const int n_kv = kv_lens[(size_t) s];
            mask.assign((size_t) n_kv * n_tokens, ninf);
            for (int i = 0; i < n_tokens; i++) {
                for (int j = 0; j <= seqs[(size_t) s].n_past + i; j++) {
                    mask[(size_t) i * n_kv + j] = zero;
                }
            }
            runner_.set_input(masks[(size_t) s], mask.data(), mask.size() * sizeof(ggml_fp16_t));
        }
    }
    if (!runner_.compute(gf)) {
        return false;
    }
    if (logits) {
        logits->resize((size_t) n_seq * vocab_count);
        tensor_get(out, logits->data(), logits->size() * sizeof(float));
    }
    for (const MotSeq & s : seqs) {
        s.cache->n_used = s.n_past + n_tokens;
    }
    return true;
}

bool MotGraph::forward_nar(KvCache & cache, int ar_len, int pos_base, const float * x, int n, float t, struct ggml_tensor * pos_embd, std::vector<float> & velocity) {
    decode_.gf                = nullptr;
    struct ggml_context * ctx = runner_.begin();
    struct ggml_cgraph *  gf  = runner_.new_graph();

    struct ggml_tensor * inp_x    = graph_input(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hp_.latent_dim, n), "x");
    struct ggml_tensor * inp_pos  = graph_input(ctx, ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n), "pos");
    struct ggml_tensor * inp_time = graph_input(ctx, ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 256), "time");

    struct ggml_tensor * time = ggml_add(ctx, ggml_mul_mat(ctx, model_.time_in, inp_time), model_.time_in_b);
    time                      = ggml_add(ctx, ggml_mul_mat(ctx, model_.time_out, ggml_silu(ctx, time)), model_.time_out_b);
    struct ggml_tensor * cur  = ggml_add(ctx, ggml_mul_mat(ctx, model_.nar_in, inp_x), model_.nar_in_b);
    cur                       = ggml_add(ctx, cur, time);
    cur                       = ggml_add(ctx, cur, pos_embd);

    struct ggml_tensor *               inp_rows = graph_input(ctx, ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n), "rows");
    std::vector<MotSeq>               seqs{ MotSeq{ &cache, ar_len } };
    std::vector<struct ggml_tensor *> masks{ nullptr };
    std::vector<int>                  kv_lens{ ar_len + n };
    for (int l = 0; l < hp_.n_layer; l++) {
        const MotPath &      p = model_.layers()[(size_t) l].nar;
        struct ggml_tensor * h = attention(ctx, p, rms(ctx, cur, p.attn_norm), inp_pos, seqs, n, l, masks, kv_lens, inp_rows, gf);
        cur                    = ggml_add(ctx, cur, h);
        cur                    = ggml_add(ctx, cur, ffn(ctx, p, rms(ctx, cur, p.ffn_norm)));
    }
    cur                      = rms(ctx, cur, model_.output_norm);
    struct ggml_tensor * out = graph_output(ggml_add(ctx, ggml_mul_mat(ctx, model_.nar_out, cur), model_.nar_out_b), "velocity");
    ggml_build_forward_expand(gf, out);
    if (!runner_.alloc(gf)) {
        return false;
    }
    tensor_set(inp_x, x, (size_t) n * hp_.latent_dim * sizeof(float));
    std::vector<int32_t> pos((size_t) n);
    std::vector<int64_t> rows((size_t) n);
    for (int i = 0; i < n; i++) {
        pos[(size_t) i]  = pos_base + i;
        rows[(size_t) i] = ar_len + i;
    }
    tensor_set_i32(inp_pos, pos);
    tensor_set(inp_rows, rows.data(), rows.size() * sizeof(int64_t));
    tensor_set_f32(inp_time, timestep_features(t, 256));
    if (!runner_.compute(gf)) {
        return false;
    }
    velocity.resize((size_t) n * hp_.latent_dim);
    tensor_get(out, velocity.data(), velocity.size() * sizeof(float));
    return true;
}

std::vector<float> sinusoidal_positions(int n, int n_embd) {
    std::vector<float> pe((size_t) n * n_embd);
    for (int pos = 0; pos < n; pos++) {
        for (int i = 0; i < n_embd / 2; i++) {
            double div                                  = exp((2.0 * i) * (-log(10000.0) / n_embd));
            pe[(size_t) pos * n_embd + 2 * i]     = (float) sin(pos * div);
            pe[(size_t) pos * n_embd + 2 * i + 1] = (float) cos(pos * div);
        }
    }
    return pe;
}

std::vector<float> timestep_features(float t, int n_freq) {
    std::vector<float> out((size_t) n_freq);
    int                half = n_freq / 2;
    for (int i = 0; i < half; i++) {
        double freq                = exp(-log(10000.0) * i / half);
        out[(size_t) i]        = (float) cos(t * freq);
        out[(size_t) i + half] = (float) sin(t * freq);
    }
    return out;
}

}  // namespace yue2
