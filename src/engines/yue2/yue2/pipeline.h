#pragma once

#include "common/audio.h"
#include "vae/oobleck.h"
#include "yue2/engine.h"
#include "yue2/nar.h"

#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace yue2 {

enum class Stage { Plan, Semantic, Synthesize, Decode, Encode };

const char * stage_name(Stage stage);

struct Callbacks {
    TokenFn                                          on_token;
    std::function<void(Stage, int done, int total)>  on_progress;
    CancelFn                                         cancelled;
    std::function<void(const std::string & abc)>     on_plan;  // score is final, before the semantic stage starts
    std::function<void(const Audio & audio, int index)> on_audio;  // streamed audio, in order, as soon as each piece settles
    std::function<void(int clip, int clips)>            on_clip;   // a batch moved on to rendering this clip
    std::function<bool(std::vector<int32_t> & more)>    feed;      // codec tokens written by another engine, blocks for more, false once there are none
};

struct PlanResult {
    std::string          abc;
    std::vector<int32_t> abc_ids;
    std::vector<int32_t> prefix;
    bool                 external  = false;
    bool                 truncated = false;
    GenerateStats        stats;
};

struct SemanticResult {
    std::vector<int32_t> codec;
    bool                 truncated = false;
    GenerateStats        stats;
};

struct SongResult {
    PlanResult         plan;
    SemanticResult     semantic;
    std::vector<float> latents;  // [frames, latent_dim]
    Audio              audio;
    double             nar_seconds   = 0.0;
    double             vae_seconds   = 0.0;
    double             total_seconds = 0.0;
};

struct PipelineOptions {
    EngineOptions engine;
    int           ode_steps       = 0;  // 0 = generation config
    int           vae_core_frames = 0;  // 0 = pick from free memory
    int           context         = 0;  // 0 = generation config
};

struct StageOverrides {
    const Sampling *           abc         = nullptr;
    const Sampling *           semantic    = nullptr;
    int                        ode_steps   = 0;
    bool                       er_sde      = false;
    const std::vector<float> * src_latents = nullptr;  // renderer cover, [frames, latent_dim]
    float                      cover_noise = 1.0f;
    bool                       text_only   = false;
    std::string                src_style;  // non empty turns the cover into a flow edit between the two prompts
    std::string                src_lyrics;
    float                      edit_to = 0.0f;
    int                        stream_chunk   = 0;
    int                        stream_overlap = 25;
    bool                       stream_soft    = true;
    int                        stream_lookahead = 0;
    const std::vector<int32_t> * steer        = nullptr;  // source codec tokens for a token space cover
    float                        steer_bonus  = 0.0f;
    int                          steer_window = 0;
    bool                         steer_follow = false;
    float                        steer_teacher = 0.0f;
    int                          steer_topk    = 0;
    float                        steer_target  = 0.0f;
    bool                         steer_forward = false;
    int                          steer_run     = 0;
    float                        steer_gain    = 0.5f;
    int                          steer_ema     = 25;
    const std::vector<int32_t> * prompt_codec  = nullptr;  // real audio tokens forced into the history, the token stage continues after them
    float                        blend         = 0.0f;     // > 0 mixes the prompted logits with a run that never heard prompt_codec, 1 = prompted only
    std::string                  blend_abc;                // score and lyrics of the run without the reference
    std::string                  blend_lyrics;
    std::vector<ActiveSlider>    sliders;                  // composing stage adapters, the renderer never runs them
    int                          stream_slot = 0;          // which stream cache a fed render uses
    const std::vector<int32_t> * ref_codec   = nullptr;    // renderer reference, real audio tokens plus their latents
    const std::vector<float> *   ref_latents = nullptr;
    bool                         ref_every   = false;
    std::function<void(const std::function<void()> &)> stream_turn;  // runs one piece while holding the gpu turn, set when fed streams share the engine
    std::function<bool(const CancelFn &)> stream_yield;  // after a piece failed, waits for another stream to end, false when trying again is pointless
};

class Pipeline {
  public:
    Pipeline(const MotModel & model, OobleckVae * vae, const PipelineOptions & options);

    bool ready(std::string * err);

    bool plan(const SongRequest & request, const StageOverrides & overrides, const Callbacks & cb, PlanResult & out, std::string * err);
    bool semantic(const SongRequest & request, const PlanResult & plan, const StageOverrides & overrides, const Callbacks & cb,
                  SemanticResult & out, std::string * err);
    // same stages for several songs at once, every song keeps its own seed and callbacks
    bool plan_batch(const std::vector<SongRequest> & requests, const StageOverrides & overrides, const std::vector<Callbacks> & cbs,
                    std::vector<PlanResult> & out, std::string * err);
    bool semantic_batch(const std::vector<SongRequest> & requests, const std::vector<PlanResult> & plans, const StageOverrides & overrides,
                        const std::vector<Callbacks> & cbs, std::vector<SemanticResult> & out, std::string * err);
    bool synthesize(const SongRequest & request, const PlanResult & plan, const SemanticResult & semantic, const StageOverrides & overrides,
                    const Callbacks & cb, std::vector<float> & latents, std::string * err);
    bool decode(const std::vector<float> & latents, const Callbacks & cb, Audio & out, std::string * err);
    bool generate(const SongRequest & request, const StageOverrides & overrides, const Callbacks & cb, SongResult & out, std::string * err);
    // writes the performance (or takes the given one) and renders and decodes it piece by piece while it goes, skip drops leading frames
    bool stream(const SongRequest & request, const PlanResult & plan, const StageOverrides & overrides, const Callbacks & cb,
                const std::vector<int32_t> * given, int skip, SemanticResult & sem, std::vector<float> & latents, Audio & audio, std::string * err);

    const MotModel & model() const { return model_; }
    OobleckVae *     vae() const { return vae_; }
    int              context() const;
    int              ode_steps(const StageOverrides & overrides) const;
    int              vae_core_frames() const;

    // frees KV caches and compute buffers between requests, weights stay loaded
    void   release();
    size_t scratch_bytes() const { return engine_.vram_bytes(); }

  private:
    const MotModel & model_;
    OobleckVae *     vae_;
    PipelineOptions  opt_;
    MotEngine        engine_;
};

}  // namespace yue2
