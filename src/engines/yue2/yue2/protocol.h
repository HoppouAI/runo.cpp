#pragma once

#include <cstdint>
#include <string>

namespace yue2 {

// Token ids and prompt protocol shared with the reference yue2 package.
namespace proto {

constexpr int32_t EOD          = 151643;
constexpr int32_t ABC_START    = 151847;
constexpr int32_t ABC_END      = 151848;
constexpr int32_t MUSIC_START  = 151851;
constexpr int32_t MUSIC_END    = 151852;
constexpr int32_t CODEC_OFFSET = 151853;
constexpr int32_t CODEC_SIZE   = 32768;
constexpr int32_t LATENT_START = 184621;
constexpr int32_t LATENT_END   = 184622;
constexpr int32_t LATENT_PAD   = 184623;
constexpr int32_t VOCAB_SIZE   = 184704;
constexpr int32_t CONTEXT      = 24576;
constexpr int32_t LATENT_DIM   = 64;
constexpr int32_t SAMPLE_RATE  = 48000;

constexpr const char * VERSION = "yue2-native-v1";

enum class Cot { Off, Melody, Full };

const char * instruction(Cot cot);
const char * cot_name(Cot cot);
bool         parse_cot(const std::string & text, Cot & out);

}  // namespace proto

struct Sampling {
    float temperature        = 1.0f;
    float top_p              = 0.95f;
    int   top_k              = 100;
    float repetition_penalty = 1.2f;
    int   penalty_window     = 50;
    int   min_tokens         = 200;
    int   max_tokens         = 9000;

    static Sampling abc_default() { return { 0.7f, 0.9f, 30, 1.005f, 100, 32, 4096 }; }
    static Sampling semantic_default() { return {}; }
};

struct GenerationConfig {
    Sampling abc      = Sampling::abc_default();
    Sampling semantic = Sampling::semantic_default();
    int      ode_steps = 32;
    int      context   = proto::CONTEXT;
};

struct SongRequest {
    std::string style;
    std::string lyrics;
    proto::Cot  cot        = proto::Cot::Full;
    uint64_t    seed       = 831001;
    std::string abc;         // external score, empty = plan one
    bool        has_abc    = false;
    std::string abc_prefix;  // opening of the score the planner has to continue from
    float       cfg_scale  = -1.0f;  // negative = protocol default
    float       cfg_lyrics = -1.0f;  // music token guidance toward the lyrics alone, negative = same as cfg_scale
    std::string id         = "song";

    float guidance() const { return cfg_scale >= 0.0f ? cfg_scale : (cot == proto::Cot::Off ? 1.01f : 1.0f); }
    float lyrics_guidance() const { return cfg_lyrics >= 0.0f ? cfg_lyrics : guidance(); }
    std::string prompt_text() const;
};

}  // namespace yue2
