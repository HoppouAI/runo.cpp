#include "sheetsage/decoder.h"

#include "common/backend.h"
#include "common/log.h"

#include <cmath>

namespace yue2::sheetsage {

Decoder::Decoder(const Model & model) : model_(model), hp_(model.hparams()), runner_(2048) {}

Decoder::~Decoder() {
    free_cache();
}

void Decoder::release() {
    free_cache();
    runner_.release();
}

void Decoder::free_cache() {
    if (cache_buf_) {
        ggml_backend_buffer_free(cache_buf_);
        cache_buf_ = nullptr;
    }
    if (cache_ctx_) {
        ggml_free(cache_ctx_);
        cache_ctx_ = nullptr;
    }
    cache_.clear();
}

bool Decoder::init(int max_tokens, std::string * err) {
    free_cache();
    max_tokens_ = max_tokens;
    n_memory_   = hp_.window_frames();
    struct ggml_init_params params = { ggml_tensor_overhead() * (size_t) hp_.dec_layers * 4, nullptr, true };
    cache_ctx_                     = ggml_init(params);
    for (int l = 0; l < hp_.dec_layers; l++) {
        LayerCache c;
        c.k  = ggml_new_tensor_2d(cache_ctx_, GGML_TYPE_F16, hp_.dec_embd, max_tokens);
        c.v  = ggml_new_tensor_2d(cache_ctx_, GGML_TYPE_F16, hp_.dec_embd, max_tokens);
        c.ck = ggml_new_tensor_2d(cache_ctx_, GGML_TYPE_F16, hp_.dec_embd, hp_.window_frames());
        c.cv = ggml_new_tensor_2d(cache_ctx_, GGML_TYPE_F16, hp_.dec_embd, hp_.window_frames());
        cache_.push_back(c);
    }
    cache_buf_ = ggml_backend_alloc_ctx_tensors(cache_ctx_, backend().main());
    if (!cache_buf_) {
        if (err) *err = "failed to allocate the sheetsage decoder cache";
        return false;
    }
    ggml_backend_buffer_clear(cache_buf_, 0);
    n_past_ = 0;
    return true;
}

struct ggml_tensor * Decoder::norm(struct ggml_context * ctx, struct ggml_tensor * x, const NormW & w) {
    return ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, x, 1e-5f), w.w), w.b);
}

struct ggml_tensor * Decoder::linear(struct ggml_context * ctx, struct ggml_tensor * x, const LinearW & w) {
    return ggml_add(ctx, ggml_mul_mat(ctx, w.w, x), w.b);
}

bool Decoder::begin_window(const std::vector<float> & memory, int n_memory, std::string * err) {
    if (n_memory < 1 || n_memory > hp_.window_frames()) {
        if (err) *err = "decoder memory length does not match the window";
        return false;
    }
    // a short window only fills and attends the first rows of the cross cache
    n_memory_                 = n_memory;
    struct ggml_context * ctx = runner_.begin();
    struct ggml_cgraph *  gf  = runner_.new_graph();
    struct ggml_tensor *  mem = graph_input(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hp_.dec_embd, n_memory), "memory");
    for (int l = 0; l < hp_.dec_layers; l++) {
        const DecoderLayer & dl = model_.dec[(size_t) l];
        const LayerCache &   c  = cache_[(size_t) l];
        ggml_build_forward_expand(gf, ggml_cpy(ctx, linear(ctx, mem, dl.ck), ggml_view_2d(ctx, c.ck, hp_.dec_embd, n_memory, c.ck->nb[1], 0)));
        ggml_build_forward_expand(gf, ggml_cpy(ctx, linear(ctx, mem, dl.cv), ggml_view_2d(ctx, c.cv, hp_.dec_embd, n_memory, c.cv->nb[1], 0)));
    }
    if (!runner_.alloc(gf)) {
        if (err) *err = "failed to allocate the cross attention graph";
        return false;
    }
    tensor_set(mem, memory.data(), memory.size() * sizeof(float));
    if (!runner_.compute(gf)) {
        if (err) *err = "cross attention projection failed";
        return false;
    }
    n_past_ = 0;
    return true;
}

struct ggml_tensor * Decoder::attend(struct ggml_context * ctx, struct ggml_tensor * q, struct ggml_tensor * k, struct ggml_tensor * v,
                                     struct ggml_tensor * mask, int n_kv, int n_tokens) {
    const int H = hp_.dec_heads;
    const int D = hp_.dec_embd / H;
    size_t    row = ggml_row_size(k->type, D);
    struct ggml_tensor * K = ggml_view_3d(ctx, k, D, n_kv, H, k->nb[1], row, 0);
    struct ggml_tensor * V = ggml_view_3d(ctx, v, D, n_kv, H, v->nb[1], row, 0);
    struct ggml_tensor * Q = ggml_permute(ctx, ggml_reshape_3d(ctx, q, D, H, n_tokens), 0, 2, 1, 3);
    struct ggml_tensor * a = ggml_flash_attn_ext(ctx, Q, K, V, mask, 1.0f / sqrtf((float) D), 0.0f, 0.0f);
    ggml_flash_attn_ext_set_prec(a, GGML_PREC_F32);
    return ggml_reshape_2d(ctx, a, hp_.dec_embd, n_tokens);
}

bool Decoder::forward(const std::vector<int> & tokens, std::vector<float> & logits, std::string * err) {
    const int n = (int) tokens.size();
    if (n_past_ + n > max_tokens_) {
        if (err) *err = "sheetsage decoder exceeded max_output_seq_len";
        return false;
    }
    struct ggml_context * ctx = runner_.begin();
    struct ggml_cgraph *  gf  = runner_.new_graph();

    struct ggml_tensor * inp_tok = graph_input(ctx, ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n), "tokens");
    struct ggml_tensor * inp_pos = graph_input(ctx, ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n), "pos");
    struct ggml_tensor * mask    = nullptr;
    if (n > 1) {
        mask = graph_input(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_past_ + n, n), "mask");
    }
    struct ggml_tensor * h = ggml_add(ctx, ggml_get_rows(ctx, model_.dec_token_embd, inp_tok), ggml_get_rows(ctx, model_.dec_pos_embd, inp_pos));
    h                      = norm(ctx, h, model_.dec_embd_norm);
    const int n_kv         = n_past_ + n;
    for (int l = 0; l < hp_.dec_layers; l++) {
        const DecoderLayer & dl = model_.dec[(size_t) l];
        const LayerCache &   c  = cache_[(size_t) l];
        struct ggml_tensor * q  = linear(ctx, h, dl.wq);
        struct ggml_tensor * k  = linear(ctx, h, dl.wk);
        struct ggml_tensor * v  = linear(ctx, h, dl.wv);
        struct ggml_tensor * k_dst = ggml_view_2d(ctx, c.k, hp_.dec_embd, n, c.k->nb[1], (size_t) n_past_ * c.k->nb[1]);
        struct ggml_tensor * v_dst = ggml_view_2d(ctx, c.v, hp_.dec_embd, n, c.v->nb[1], (size_t) n_past_ * c.v->nb[1]);
        ggml_build_forward_expand(gf, ggml_cpy(ctx, k, k_dst));
        ggml_build_forward_expand(gf, ggml_cpy(ctx, v, v_dst));
        h = norm(ctx, ggml_add(ctx, h, linear(ctx, attend(ctx, q, c.k, c.v, mask, n_kv, n), dl.wo)), dl.attn_norm);
        h = norm(ctx, ggml_add(ctx, h, linear(ctx, attend(ctx, linear(ctx, h, dl.cq), c.ck, c.cv, nullptr, n_memory_, n), dl.co)), dl.cross_norm);
        h = norm(ctx, ggml_add(ctx, h, linear(ctx, ggml_gelu_erf(ctx, linear(ctx, h, dl.ffn_up)), dl.ffn_down)), dl.ffn_norm);
    }
    struct ggml_tensor * last = ggml_view_2d(ctx, h, hp_.dec_embd, 1, h->nb[1], (size_t) (n - 1) * h->nb[1]);
    struct ggml_tensor * out  = graph_output(ggml_mul_mat(ctx, model_.dec_token_embd, last), "logits");
    ggml_build_forward_expand(gf, out);
    if (!runner_.alloc(gf)) {
        if (err) *err = "failed to allocate the sheetsage decoder graph";
        return false;
    }
    std::vector<int32_t> tok(tokens.begin(), tokens.end());
    std::vector<int32_t> pos((size_t) n);
    for (int i = 0; i < n; i++) {
        pos[(size_t) i] = n_past_ + i + 2;  // BART learned positions carry a fixed offset of 2
    }
    tensor_set_i32(inp_tok, tok);
    tensor_set_i32(inp_pos, pos);
    if (mask) {
        std::vector<ggml_fp16_t> m((size_t) n_kv * n, ggml_fp32_to_fp16(-INFINITY));
        for (int i = 0; i < n; i++) {
            for (int j = 0; j <= n_past_ + i; j++) {
                m[(size_t) i * n_kv + j] = ggml_fp32_to_fp16(0.0f);
            }
        }
        tensor_set(mask, m.data(), m.size() * sizeof(ggml_fp16_t));
    }
    if (!runner_.compute(gf)) {
        if (err) *err = "sheetsage decoder compute failed";
        return false;
    }
    logits.resize((size_t) hp_.n_vocab);
    tensor_get(out, logits.data(), logits.size() * sizeof(float));
    n_past_ += n;
    return true;
}

}  // namespace yue2::sheetsage
