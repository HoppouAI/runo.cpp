#pragma once

#include "common/graph.h"
#include "sheetsage/model.h"

#include <vector>

namespace yue2::sheetsage {

// mert subsampler and conformer stack, encode() adds the sheetsage layer mixing head
class Encoder {
  public:
    explicit Encoder(const Model & model);
    // features, when asked for, gets one [frames * hidden] input per refined head
    bool encode(const std::vector<float> & mel, int n_frames, std::vector<float> & memory, int * n_memory, std::string * err,
                std::vector<std::vector<float>> * features = nullptr);
    // last conformer block output with no mixing, [frames * enc_embd]
    bool hidden(const std::vector<float> & mel, int n_frames, std::vector<float> & out, int * n_out, std::string * err);
    void release() { runner_.release(); }

  private:
    struct ggml_tensor * norm(struct ggml_context * ctx, struct ggml_tensor * x, const NormW & w, float eps);
    struct ggml_tensor * linear(struct ggml_context * ctx, struct ggml_tensor * x, const LinearW & w);
    struct ggml_tensor * depthwise(struct ggml_context * ctx, struct ggml_tensor * x, struct ggml_tensor * taps, int kernel);
    struct ggml_tensor * convnext(struct ggml_context * ctx, struct ggml_tensor * x, const ConvNextLayer & l);
    struct Rotary {
        struct ggml_tensor * cos = nullptr;
        struct ggml_tensor * sin  = nullptr;
        struct ggml_tensor * mask = nullptr;  // causal attention when set, [T, T] f16
    };
    struct ggml_tensor * conformer(struct ggml_context * ctx, struct ggml_tensor * x, const ConformerLayer & l, const Rotary & rot);
    struct ggml_tensor * rotate(struct ggml_context * ctx, struct ggml_tensor * x, const Rotary & rot);
    struct ggml_tensor * subsample(struct ggml_context * ctx, struct ggml_tensor * x);
    Rotary               rotary_inputs(struct ggml_context * ctx, int T);
    void                 set_bf16_rotary(const Rotary & rot, int T);

    const Model &   model_;
    const Hparams & hp_;
    GraphRunner     runner_;
};

}  // namespace yue2::sheetsage
