#pragma once

#include "common/graph.h"
#include "yue2/kv_cache.h"
#include "yue2/model.h"
#include "yue2/slider.h"

#include <memory>
#include <vector>

namespace yue2 {

struct MotSeq {
    KvCache * cache  = nullptr;
    int       n_past = 0;
};

// Builds and runs the MoT forward passes on top of the shared GraphRunner.
class MotGraph {
  public:
    explicit MotGraph(const MotModel & model);

    // tokens are [seq][token], logits get n_seq * vocab_count floats for the last token of each seq (count 0 = whole vocab)
    bool forward_ar(const std::vector<MotSeq> & seqs, const int32_t * tokens, int n_tokens, std::vector<float> * logits, int vocab_first = 0,
                    int vocab_count = 0, const std::vector<ActiveSlider> * sliders = nullptr);

    static constexpr int max_sliders = 4;

    // NAR velocity for n latent slots (START, frames, END) on top of ar_len cached AR slots.
    // x and velocity are [n, latent_dim] frame major. pos_embd holds the sinusoidal table [n_embd, n].
    bool forward_nar(KvCache & cache, int ar_len, int pos_base, const float * x, int n, float t, struct ggml_tensor * pos_embd, std::vector<float> & velocity);

    static int max_nodes(const MotHparams & hp, int n_seq);

    void   release() {
        decode_.gf = nullptr;
        runner_.release();
    }
    size_t buffer_bytes() const { return runner_.buffer_bytes(); }

  private:
    // the last single token graph, reused while the caches and padded kv lengths stay the same
    struct Decode {
        struct ggml_cgraph *              gf = nullptr;
        std::vector<const void *>         key;
        struct ggml_tensor *              tokens = nullptr;
        struct ggml_tensor *              pos    = nullptr;
        struct ggml_tensor *              rows   = nullptr;
        struct ggml_tensor *              last   = nullptr;
        struct ggml_tensor *              out    = nullptr;
        std::vector<struct ggml_tensor *> masks;
    };
    struct ggml_tensor * attention(struct ggml_context * ctx, const MotPath & p, struct ggml_tensor * cur, struct ggml_tensor * pos,
                                   const std::vector<MotSeq> & seqs, int n_tokens, int layer, const std::vector<struct ggml_tensor *> & masks,
                                   const std::vector<int> & kv_lens, struct ggml_tensor * rows, struct ggml_cgraph * gf,
                                   const std::vector<ActiveSlider> * sliders = nullptr);
    struct ggml_tensor * slider_delta(struct ggml_context * ctx, const Slider & s, const SliderGroup & g, float strength, struct ggml_tensor * x);
    struct ggml_tensor * ffn(struct ggml_context * ctx, const MotPath & p, struct ggml_tensor * cur);
    struct ggml_tensor * rms(struct ggml_context * ctx, struct ggml_tensor * x, struct ggml_tensor * w);
    struct ggml_tensor * rope(struct ggml_context * ctx, struct ggml_tensor * x, struct ggml_tensor * pos);

    const MotModel &   model_;
    const MotHparams & hp_;
    GraphRunner        runner_;
    Decode             decode_;
};

std::vector<float> sinusoidal_positions(int n, int n_embd);
std::vector<float> timestep_features(float t, int n_freq);

}  // namespace yue2
