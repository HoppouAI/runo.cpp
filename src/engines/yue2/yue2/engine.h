#pragma once

#include "common/rng.h"
#include "yue2/graph.h"
#include "yue2/kv_cache.h"
#include "yue2/model.h"
#include "yue2/sampler.h"

#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace yue2 {

using CancelFn = std::function<bool()>;
using TokenFn  = std::function<void(Phase phase, int32_t token, int step, int budget)>;

struct GenerateStats {
    int    prefix_tokens  = 0;
    int    output_tokens  = 0;
    bool   truncated      = false;
    double prefill_seconds = 0.0;
    double seconds         = 0.0;
};

struct EngineOptions {
    int            kv_size    = 24576;
    enum ggml_type kv_type    = GGML_TYPE_F16;
    int            ubatch     = 1024;
};

// one song in a batched AR pass, an empty negative means no cfg
struct GenerateLane {
    std::vector<int32_t> prefix;
    std::vector<int32_t> negative;
    float                cfg_scale = 1.0f;
    // optional third run without style or lyrics, mixed as text + text_cfg * (negative - text) + cfg_scale * (cond - negative)
    std::vector<int32_t> text_negative;
    float                text_cfg = 1.0f;
    // dual guidance: text_negative is the prompt without lyrics, mixed as negative + cfg_scale * (text - negative) + text_cfg * (cond - text)
    bool                 lyric_split = false;
    std::vector<ActiveSlider> sliders;  // the first lane's apply to the whole batch
    SamplerOptions       sampler;
    uint64_t             seed = 0;
    TokenFn              on_token;
    std::vector<int32_t> tokens;
    GenerateStats        stats;
};

constexpr int MAX_LANES = 8;

// Owns the KV caches and drives prefill, sampling loops and NAR velocity calls.
class MotEngine {
  public:
    MotEngine(const MotModel & model, const EngineOptions & options);

    bool ready(std::string * err);

    // Autoregressive generation of one phase; the negative prefix enables CFG when cfg_scale != 1.
    bool generate(const std::vector<int32_t> & prefix, const std::vector<int32_t> * negative, float cfg_scale,
                  const SamplerOptions & sampler, uint64_t seed, const TokenFn & on_token, const CancelFn & cancelled,
                  std::vector<int32_t> & tokens, GenerateStats & stats, std::string * err);
    // every lane decodes in the same forward pass, lanes with the same prefix share one prefill
    bool generate_batch(std::vector<GenerateLane> & lanes, const CancelFn & cancelled, std::string * err);

    // Prefills tokens into cache slot 0 with the AR path, leaving the slots after them for NAR frames.
    bool prefill(const std::vector<int32_t> & tokens, const CancelFn & cancelled, std::string * err, int cache = 0);
    // like prefill but keeps what the cache already holds and appends after it
    bool extend(const std::vector<int32_t> & tokens, const CancelFn & cancelled, std::string * err, int cache = 0);

    // Velocity for [n, latent_dim] frames (START and END slots included) after the prefilled AR prefix.
    bool velocity(const float * x, int n, float t, struct ggml_tensor * pos_embd, std::vector<float> & out, int pos_base = -1, int cache = 0);

    // Makes sure cache 0 can hold this many slots before a prefill + NAR pass.
    bool reserve(int slots, std::string * err, int cache = 0);
    // Drops the KV caches and compute buffers; they come back on the next call that needs them.
    void   release();
    size_t vram_bytes() const;

    const EngineOptions & options() const { return opt_; }
    const MotModel &      model() const { return model_; }
    KvCache &             cache(int index) { return *caches_[(size_t) index]; }
    // cache 2 streams the first song, songs streaming beside it get their own past the lane caches
    int                   stream_cache(int slot);
    // frees one cache, the others keep what they hold
    void                  free_cache(int index);

  private:
    bool ensure_slots(int index, int slots, std::string * err);
    int  lane_cache(int lane, int which);
    bool prefill_into(KvCache & cache, const std::vector<int32_t> & tokens, bool want_logits, std::vector<float> * logits,
                      const CancelFn & cancelled, std::string * err, int vocab_first = 0, int vocab_count = 0,
                      const std::vector<ActiveSlider> * sliders = nullptr);
    bool append_into(KvCache & cache, const std::vector<int32_t> & tokens, bool want_logits, std::vector<float> * logits,
                     const CancelFn & cancelled, std::string * err, int vocab_first = 0, int vocab_count = 0,
                     const std::vector<ActiveSlider> * sliders = nullptr);

    const MotModel &                      model_;
    EngineOptions                         opt_;
    MotGraph                              graph_;
    std::vector<std::unique_ptr<KvCache>> caches_;
};

}  // namespace yue2
