#pragma once

#include "common/audio.h"
#include "common/graph.h"
#include "sheetsage/encoder.h"
#include "sheetsage/model.h"

#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace yue2::audiotok {

struct Hparams {
    int    window        = 512;
    int    embd          = 512;
    int    layers        = 8;
    int    heads         = 8;
    int    ff            = 2048;
    int    vocab         = 32768;
    double chunk_seconds = 30.0;  // 0 encodes the whole song in one pass
    bool   cvq           = false;  // cosine codebook head instead of the windowed transformer
    int    cvq_dim       = 256;
    int    cvq_hidden    = 0;
    int    offset        = 0;  // frame t of the features gives code t + offset
    bool   instnorm      = true;
    bool   level_fit     = false;
    float  level_lo      = -21.0f;
    float  level_hi      = -13.0f;
};

struct Block {
    sheetsage::NormW   attn_norm;
    sheetsage::LinearW wq, wk, wv, wo;
    sheetsage::NormW   ffn_norm;
    sheetsage::LinearW up, down;
};

// turns real audio into YuE2 semantic codes at 25 Hz, MERT block features into a windowed transformer head
class Tokenizer {
  public:
    Tokenizer();
    bool load(const std::string & path, const sheetsage::ModelOptions & options, std::string * err);
    bool tokenize(const Audio & audio, const std::function<void(int, int)> & progress, const std::function<bool()> & cancelled,
                  std::vector<int32_t> & codes, std::string * err);
    void release();

    int    frame_hz() const;
    size_t weight_bytes() const { return model_.weight_bytes(); }

  private:
    void add_head(const GgufFile & file, WeightStore & store);
    bool features(const std::vector<float> & mono, const std::function<void(int, int)> & progress, const std::function<bool()> & cancelled,
                  std::vector<float> & feats, int * n_frames, std::string * err);
    bool predict(const std::vector<float> & window, std::vector<int32_t> & pred, std::string * err);
    bool predict_cvq(const std::vector<float> & feats, int n, std::vector<int32_t> & codes, std::string * err);

    sheetsage::Model                    model_;
    std::unique_ptr<sheetsage::Encoder> encoder_;
    Hparams                             hp_;
    GraphRunner                         runner_;

    sheetsage::LinearW   inp_;
    struct ggml_tensor * pos_ = nullptr;
    std::vector<Block>   blocks_;
    sheetsage::NormW     norm_;
    sheetsage::LinearW   head_;

    sheetsage::NormW     adapter_norm_;
    struct ggml_tensor * gate_     = nullptr;
    struct ggml_tensor * up_       = nullptr;
    struct ggml_tensor * down_     = nullptr;
    sheetsage::LinearW   proj_;
    struct ggml_tensor * codebook_ = nullptr;  // unit rows already divided by tau
};

}  // namespace yue2::audiotok
