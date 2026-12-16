#pragma once

#include "common/gguf_file.h"
#include "common/weights.h"
#include "tokenizer/bpe.h"
#include "yue2/protocol.h"

#include <memory>
#include <string>
#include <vector>

namespace yue2 {

struct MotHparams {
    int   n_layer     = 28;
    int   n_embd      = 2048;
    int   n_head      = 16;
    int   n_head_kv   = 8;
    int   head_dim    = 128;
    int   n_ff        = 6144;
    int   n_vocab     = 184704;
    int   n_ctx       = 24576;
    int   latent_dim  = 64;
    int   max_latent  = 24576;
    float rms_eps     = 1e-6f;
    float rope_base   = 1000000.0f;
    float time_shift  = 1.0f;

    std::vector<int> base_layer;  // depth grown models: the original layer each one came from, -1 for an inserted layer

    int n_embd_kv() const { return n_head_kv * head_dim; }

    int slider_layer(int layer, int slider_layers) const {
        if (slider_layers == n_layer) return layer;
        if (base_layer.empty()) return -1;
        const int b = base_layer[(size_t) layer];
        return b < slider_layers ? b : -1;
    }
};

// One attention plus mlp path; every layer carries an AR and a NAR copy.
struct MotPath {
    struct ggml_tensor * attn_norm   = nullptr;
    struct ggml_tensor * wq          = nullptr;
    struct ggml_tensor * wk          = nullptr;
    struct ggml_tensor * wv          = nullptr;
    struct ggml_tensor * wo          = nullptr;
    struct ggml_tensor * q_norm      = nullptr;
    struct ggml_tensor * k_norm      = nullptr;
    struct ggml_tensor * ffn_norm    = nullptr;
    struct ggml_tensor * ffn_gate    = nullptr;
    struct ggml_tensor * ffn_up      = nullptr;
    struct ggml_tensor * ffn_down    = nullptr;
};

struct MotLayer {
    MotPath ar;
    MotPath nar;
};

struct MotModelOptions {
    std::string device;
    bool        load_nar = true;  // planning only servers can skip the NAR half
};

class MotModel {
  public:
    bool load(const std::string & path, const MotModelOptions & options, std::string * err);

    const MotHparams &          hparams() const { return hp_; }
    const std::vector<MotLayer> & layers() const { return layers_; }
    const BpeTokenizer &        tokenizer() const { return tokenizer_; }
    const GenerationConfig &    generation_config() const { return gen_; }
    const std::string &         path() const { return path_; }
    size_t                      weight_bytes() const { return store_ ? store_->bytes() : 0; }
    bool                        has_nar() const { return nar_in != nullptr; }

    struct ggml_tensor * token_embd  = nullptr;
    struct ggml_tensor * output_norm = nullptr;
    struct ggml_tensor * output      = nullptr;
    struct ggml_tensor * nar_in      = nullptr;
    struct ggml_tensor * nar_in_b    = nullptr;
    struct ggml_tensor * nar_out     = nullptr;
    struct ggml_tensor * nar_out_b   = nullptr;
    struct ggml_tensor * time_in     = nullptr;
    struct ggml_tensor * time_in_b   = nullptr;
    struct ggml_tensor * time_out    = nullptr;
    struct ggml_tensor * time_out_b  = nullptr;

  private:
    bool read_hparams(const GgufFile & file, std::string * err);
    bool read_generation_config(const GgufFile & file);
    void load_path(const GgufFile & file, const std::string & prefix, MotPath & path);

    MotHparams                   hp_;
    GenerationConfig             gen_;
    std::vector<MotLayer>        layers_;
    BpeTokenizer                 tokenizer_;
    std::unique_ptr<WeightStore> store_;
    std::string                  path_;
};

}  // namespace yue2
