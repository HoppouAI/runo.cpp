#pragma once

#include "common/graph.h"
#include "sheetsage/model.h"

#include <string>
#include <vector>

namespace yue2::sheetsage {

// BART style decoder with a self attention KV cache and per window cross attention K/V.
class Decoder {
  public:
    explicit Decoder(const Model & model);
    ~Decoder();
    Decoder(const Decoder &)             = delete;
    Decoder & operator=(const Decoder &) = delete;

    bool init(int max_tokens, std::string * err);
    void release();  // frees the caches and compute buffers, init brings them back
    // projects the encoder memory into every layer's cross attention K/V and clears the history
    bool begin_window(const std::vector<float> & memory, int n_memory, std::string * err);
    // feeds tokens at the current position and returns the logits of the last one
    bool forward(const std::vector<int> & tokens, std::vector<float> & logits, std::string * err);
    int  n_past() const { return n_past_; }
    void reset() { n_past_ = 0; }

  private:
    struct LayerCache {
        struct ggml_tensor * k = nullptr;
        struct ggml_tensor * v = nullptr;
        struct ggml_tensor * ck = nullptr;
        struct ggml_tensor * cv = nullptr;
    };

    struct ggml_tensor * norm(struct ggml_context * ctx, struct ggml_tensor * x, const NormW & w);
    struct ggml_tensor * linear(struct ggml_context * ctx, struct ggml_tensor * x, const LinearW & w);
    struct ggml_tensor * attend(struct ggml_context * ctx, struct ggml_tensor * q, struct ggml_tensor * k, struct ggml_tensor * v,
                                struct ggml_tensor * mask, int n_kv, int n_tokens);
    void                 free_cache();

    const Model &           model_;
    const Hparams &         hp_;
    GraphRunner             runner_;
    struct ggml_context *   cache_ctx_ = nullptr;
    ggml_backend_buffer_t   cache_buf_ = nullptr;
    std::vector<LayerCache> cache_;
    int                     max_tokens_ = 0;
    int                     n_memory_   = 0;
    int                     n_past_     = 0;
};

}  // namespace yue2::sheetsage
