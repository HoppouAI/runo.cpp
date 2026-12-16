#pragma once

#include "common/audio.h"
#include "common/graph.h"
#include "common/weights.h"

#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace yue2 {

struct VaeHparams {
    int              sample_rate    = 48000;
    int              latent_dim     = 64;
    int              enc_latent_dim = 128;
    int              channels       = 64;
    int              audio_channels = 2;
    int              ratio          = 1920;
    int              core_frames    = 1024;
    int              halo_frames    = 16;
    std::vector<int> c_mults;
    std::vector<int> strides;
};

struct Snake {
    struct ggml_tensor * alpha_exp = nullptr;  // exp(alpha) [1, C]
    struct ggml_tensor * beta_inv  = nullptr;  // 1 / exp(beta) [1, C]
};

struct ResUnit {
    Snake                snake1, snake2;
    struct ggml_tensor * conv1_w = nullptr;  // [7, C, C]
    struct ggml_tensor * conv1_b = nullptr;
    struct ggml_tensor * conv2_w = nullptr;  // [1, C, C]
    struct ggml_tensor * conv2_b = nullptr;
    int                  dilation = 1;
};

struct DecoderBlock {
    Snake                snake;
    struct ggml_tensor * up_w = nullptr;  // [IC, K*OC] pre permuted for the GEMM + col2im path
    struct ggml_tensor * up_b = nullptr;
    int                  in_ch = 0, out_ch = 0, stride = 1, kernel = 2, pad = 1;
    ResUnit              res[3];
};

struct EncoderBlock {
    ResUnit              res[3];
    Snake                snake;
    struct ggml_tensor * down_w = nullptr;  // [K, IC, OC]
    struct ggml_tensor * down_b = nullptr;
    int                  stride = 1, pad = 1;
};

struct VaeOptions {
    std::string    device;
    bool           load_encoder = true;
    enum ggml_type conv_type    = GGML_TYPE_F16;
};

class OobleckVae {
  public:
    bool load(const std::string & path, const VaeOptions & options, std::string * err);

    // latents are frame major [frames, latent_dim]; progress reports decoded tiles
    bool decode(const std::vector<float> & latents, int core_frames, Audio & out, const std::function<bool()> & cancelled,
                const std::function<void(int, int)> & progress, std::string * err);
    bool encode(const Audio & audio, std::vector<float> & latents, std::string * err);

    int64_t natural_output_length(int64_t frames) const;
    bool    has_encoder() const { return !enc_blocks_.empty(); }
    const VaeHparams & hparams() const { return hp_; }
    size_t             weight_bytes() const { return store_ ? store_->bytes() : 0; }

    // largest tile whose decode scratch fits comfortably in free_bytes
    int  core_frames_for(size_t free_bytes) const;
    void release();  // drops the compute buffers until the next decode/encode

  private:
    friend struct VaeGraphs;
    bool load_snake(const GgufFile & file, const std::string & prefix, Snake & snake);
    bool load_conv(const GgufFile & file, const std::string & prefix, struct ggml_tensor *& w, struct ggml_tensor *& b, bool bias);
    bool load_conv_transposed(const GgufFile & file, const std::string & prefix, DecoderBlock & block);
    bool load_res_unit(const GgufFile & file, const std::string & prefix, ResUnit & unit, int dilation);

    VaeHparams                   hp_;
    VaeOptions                   opt_;
    std::unique_ptr<WeightStore> store_;
    std::unique_ptr<GraphRunner> runner_;
    struct ggml_tensor *         dec_in_w = nullptr, *dec_in_b = nullptr;
    std::vector<DecoderBlock>    dec_blocks_;
    Snake                        dec_out_snake_;
    struct ggml_tensor *         dec_out_w = nullptr;
    struct ggml_tensor *         enc_in_w = nullptr, *enc_in_b = nullptr;
    std::vector<EncoderBlock>    enc_blocks_;
    Snake                        enc_out_snake_;
    struct ggml_tensor *         enc_out_w = nullptr, *enc_out_b = nullptr;
};

}  // namespace yue2
