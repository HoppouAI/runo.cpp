#pragma once

#include "yue2/pipeline.h"

#include "json/json.hpp"

#include <string>

namespace yue2 {

struct SliderUse {
    std::string name;  // slider model name (file stem)
    float       strength = 1.0f;
};

// JSON request shared by the CLI, the server and the C API. Every field has a default.
struct Request {
    SongRequest          song;
    Sampling             abc_sampling;
    Sampling             semantic_sampling;
    bool                 has_abc_sampling      = false;
    bool                 has_semantic_sampling = false;
    int                  ode_steps             = 0;
    std::string          solver                = "midpoint";  // midpoint, er_sde
    std::string          vae;                                 // "" (vae file stem to decode with, empty keeps the loaded one)
    std::string          output_format         = "mp3";  // mp3, wav16, wav24, wav32
    int                  mp3_bitrate           = 192;
    std::vector<int32_t> abc_ids;          // exact planner tokens when re-synthesizing
    std::vector<int32_t> semantic_tokens;  // codec tokens, skips the AR stages when present
    std::string          stage = "audio";  // plan, semantic, audio
    std::vector<float>   src_latents;      // source song from the multipart part, never echoed back in json
    float                cover_noise = 1.0f;   // 1 (how far the renderer noises src_latents before redrawing them)
    bool                 text_only   = false;  // false (renderer ignores the codec tokens and follows the text)
    std::string          src_style;            // flow edit cover: the source's style, empty = plain cover
    std::string          src_lyrics;
    float                edit_to     = 0.0f;   // 0 (flow edit stops here and plain sampling finishes the song)
    int                  stream_chunk   = 0;   // 0 (render in pieces of this many frames the way streaming will)
    int                  stream_overlap = 25;  // 25 (frames each piece shares with the one before it)
    bool                 stream_soft    = true;   // true (crossfade the overlap instead of a hard hold)
    int                  stream_lookahead = 0;    // 0 (frames past each piece rendered and dropped so its tail has context)
    std::vector<int32_t> steer_tokens;         // source codec tokens the semantic stage leans toward
    float                steer        = 0.0f;  // 0 (logit bonus on the source token at the pointer)
    int                  steer_window = 0;     // 0 (source frames either side that also get a halving bonus)
    bool                 steer_follow = false; // false (pointer follows the matched source frame instead of the clock)
    float                steer_teacher = 0.0f; // 0 (chance the source token goes back into the history instead of the pick)
    int                  steer_topk = 0;       // 0 (only nudge a source token the model already ranks in its top k)
    float                steer_target = 0.0f;  // 0 (share of source picks the bonus adapts to hold)
    bool                 steer_forward = false; // false (bonus and follow only look ahead of the pointer, no replaying passed frames)
    int                  steer_run     = 0;     // 0 (longest run of source frames before the bonus rests)
    float                steer_gain    = 0.5f;  // 0.5 (target controller step)
    int                  steer_ema     = 25;    // 25 (frames the source share is averaged over)
    float                blend         = 0.0f;  // 0 (share of the run that heard prompt_tokens, the rest comes from a run that did not)
    std::string          blend_abc;             // score for the run without the reference, empty = same score
    std::string          blend_lyrics;          // lyrics for the run without the reference, empty = same lyrics
    std::vector<int32_t> prompt_tokens;        // real audio codec tokens forced in front of the performance
    bool                 cut_prompt = true;    // true (the forced part is dropped from the audio)
    bool                 stream     = false;   // false (render and decode in pieces while the performance is written, job serves the pieces)
    std::vector<int32_t> ref_tokens;           // renderer reference clip tokens, needs ref_latents from the multipart part
    std::vector<float>   ref_latents;          // [ref frames * 64], never echoed back in json
    bool                 ref_every = false;    // false (only the first piece hears the reference)
    std::vector<SliderUse>    sliders;         // [] (composing stage sliders by name, strength 0 to 2, 1 is the trained end)
    std::vector<ActiveSlider> active_sliders;  // filled in by the service once the files are loaded, never echoed

    StageOverrides overrides() const;
};

bool           request_from_json(const nlohmann::json & j, Request & out, std::string * err);
nlohmann::json request_to_json(const Request & request);
nlohmann::json request_defaults();
nlohmann::json sampling_to_json(const Sampling & s);
nlohmann::json plan_to_json(const PlanResult & plan);
nlohmann::json semantic_to_json(const SemanticResult & semantic);
nlohmann::json stats_to_json(const GenerateStats & stats);

}  // namespace yue2
