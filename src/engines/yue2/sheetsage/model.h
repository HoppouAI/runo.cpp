#pragma once

#include "common/gguf_file.h"
#include "common/weights.h"
#include "sheetsage/heads.h"
#include "sheetsage/vocab.h"

#include <cmath>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace yue2::sheetsage {

struct Hparams {
    int   sample_rate    = 24000;
    int   n_mels         = 128;
    int   n_fft          = 2048;
    int   win_length     = 2048;
    int   hop_length     = 240;
    int   enc_embd       = 1024;
    int   enc_ff         = 4096;
    int   enc_layers     = 24;
    int   enc_heads      = 16;
    int   conv_kernel    = 31;
    float rope_base      = 10000.0f;
    float enc_eps        = 1e-5f;
    float sub_eps        = 1e-6f;
    bool  enc_causal     = false;
    std::vector<int> sub_channels = { 128, 512, 1024 };
    std::vector<int> sub_depths   = { 3, 4, 5 };

    int    dec_embd        = 512;
    int    dec_layers      = 6;
    int    dec_heads       = 8;
    int    dec_ff          = 2048;
    int    max_output_len  = 5120;
    int    n_vocab         = 31678;
    int    time_hz         = 100;
    double window_seconds  = 300.0;

    int frame_stride() const { return hop_length * 4; }
    int window_samples() const { return (int) std::lround(window_seconds * sample_rate); }
    int window_frames() const { return window_samples() / frame_stride(); }
};

struct LinearW {
    struct ggml_tensor * w = nullptr;
    struct ggml_tensor * b = nullptr;
};

struct NormW {
    struct ggml_tensor * w = nullptr;
    struct ggml_tensor * b = nullptr;
};

struct ConvNextLayer {
    struct ggml_tensor * dw_w = nullptr;  // [7, C] depthwise taps
    struct ggml_tensor * dw_b = nullptr;
    NormW                norm;
    LinearW              fc1;
    struct ggml_tensor * grn_w = nullptr;
    struct ggml_tensor * grn_b = nullptr;
    LinearW              fc2;
};

struct SubBlock {
    NormW                      resample_norm;
    struct ggml_tensor *       resample_w = nullptr;  // [2*C_in, C_out], stride 2 conv folded into a matmul
    struct ggml_tensor *       resample_b = nullptr;
    std::vector<ConvNextLayer> layers;
};

struct ConformerLayer {
    NormW   ffn1_norm;
    LinearW ffn1_up, ffn1_down;
    NormW   attn_norm;
    LinearW wq, wk, wv, wo;
    NormW   conv_norm;
    struct ggml_tensor * conv_pw1 = nullptr;  // [C, 2C]
    struct ggml_tensor * conv_dw  = nullptr;  // [K, C]
    NormW                conv_dw_norm;
    struct ggml_tensor * conv_pw2 = nullptr;  // [C, C]
    NormW   ffn2_norm;
    LinearW ffn2_up, ffn2_down;
    NormW   final_norm;
};

struct DecoderLayer {
    LinearW wq, wk, wv, wo;
    NormW   attn_norm;
    LinearW cq, ck, cv, co;
    NormW   cross_norm;
    LinearW ffn_up, ffn_down;
    NormW   ffn_norm;
};

struct ModelOptions {
    std::string device;
    int         n_threads = 0;
};

// also loads a mert2 gguf, which holds only the mel frontend, subsampler and conformer stack
class Model {
  public:
    using ExtraWeights = std::function<void(const GgufFile &, WeightStore &)>;

    bool load(const std::string & path, const ModelOptions & options, std::string * err);
    void add_weights(size_t n_tensors, ExtraWeights add) { extra_tensors_ = n_tensors, on_load_ = std::move(add); }
    bool backbone_only() const { return backbone_only_; }

    const Hparams & hparams() const { return hp_; }
    const Vocab &   vocab() const { return vocab_; }
    size_t          weight_bytes() const { return store_ ? store_->bytes() : 0; }

    std::vector<float> mel_fb;      // [n_freq * n_mels]
    std::vector<float> mel_window;  // [win_length]
    std::vector<float> mel_mean;
    std::vector<float> mel_std;

    std::vector<SubBlock>       sub;
    std::vector<ConformerLayer> enc;
    struct ggml_tensor *        layer_weight = nullptr;  // [enc_layers + 1] softmax mixing weights
    LinearW                     enc_proj;

    struct ggml_tensor *      dec_token_embd = nullptr;
    struct ggml_tensor *      dec_pos_embd   = nullptr;
    NormW                     dec_embd_norm;
    std::vector<DecoderLayer> dec;

    // sheetsage2-refined only
    bool                     refined() const { return !heads.empty(); }
    std::vector<FrameHead>   heads;
    std::vector<int>         bar_heads;
    std::vector<float>       bar_w, bar_b;
    std::vector<RescoreTerm> rescore;

  private:
    bool read_hparams(const GgufFile & file, std::string * err);
    void load_linear(const GgufFile & file, const std::string & name, LinearW & out, bool bias = true);
    void load_norm(const GgufFile & file, const std::string & name, NormW & out);
    struct ggml_tensor * load_resample(const GgufFile & file, const std::string & name, int c_in, int c_out);
    void load_refined(const GgufFile & file, const std::vector<std::string> & names);
    bool finish_load(const GgufFile & file, std::string * err);

    Hparams                      hp_;
    bool                         backbone_only_ = false;
    size_t                       extra_tensors_ = 0;
    ExtraWeights                 on_load_;
    Vocab                        vocab_;
    std::unique_ptr<WeightStore> store_;
};

}  // namespace yue2::sheetsage
