#pragma once

#include "flash/audio.h"
#include "flash/lm.h"

#include <condition_variable>
#include <cstdint>
#include <functional>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

namespace flash {

struct StageSampling {
    double temperature = 1.0;
    int    top_k       = 30;
    double top_p       = 0.9;
    double penalty     = 1.0;
    int    window      = 0;
};

struct SongRequest {
    std::string caption, lyrics;
    bool        keep_caption = false;  // the plan carries the caption word for word, the lm does not restate it
    std::optional<double> duration, max_duration, bpm;
    std::string keyscale, timesignature;
    uint64_t    seed  = 0;
    bool        abc   = true;   // let the lm write a score before the music tokens
    std::string score;          // a given score for covers, replaces the written one
    std::string score_start;    // the start of a score, the lm keeps it and writes the rest
    std::string reference;      // experimental, goes in the prompt's Reference slot instead of none
    std::vector<int> tokens;    // experimental, render these music tokens instead of composing
    std::string plan;           // a finished plan to reuse, the lm skips writing one
    bool        plan_only = false;  // stop after the plan so the caller can fit a score to it
    std::string prior_caption, prior_lyrics, prior_plan, prior_score;  // a source song as an earlier turn of the chat, the lm remixes it
    std::vector<int> prior_music;  // its music tokens too, so the turn reads like a song flash already made
    struct PriorTurn {
        std::string caption, lyrics, plan, score;
    };
    std::vector<PriorTurn> priors;  // more earlier turns before that one, a mashup hears both songs this way
    double      prior_guidance = 1.0;      // above 1 the new score leans harder on the earlier turn's
    std::string prior_stages   = "abc";
    std::vector<int32_t> vocal_tokens;  // experiment: a voice clip's music tokens for the dit's vocal slot
    float       vocal_scale = 1.0f;
    DitLoraPick dit_lora;
    float       loops = 0.0f;  // trips through the lm's middle block, 0 is what the server started with
    std::vector<float> init_latent;  // [frames, 128] the dit starts from this plus noise instead of pure noise
    float       init_noise = 1.0f;   // how much noise goes on top, 1 ignores the init
    std::vector<int>   prefix_tokens;  // music tokens of a song to continue, the lm writes on from them
    std::vector<float> prefix_latent;  // [frames, 128] that song's latent, the dit renders on from it
    std::vector<float> prefix_yue;     // [frames, 64] the same thing as a yue2 vae latent, translated here
    std::vector<int>   suffix_tokens;  // repaint: the song after the new part, the dit leads the new part into it
    std::vector<float> suffix_latent;  // [frames, 128] that part's latent
    std::vector<int>   render_reference_tokens;  // another song's music tokens, only the dit hears them and nothing of them is played
    std::vector<float> render_reference_latent;  // [frames, 128] that song's latent, one row per token
    std::string sampler = "ab3";
    int         steps   = 15;
    int         redo    = 16;
    bool        stream  = true;
    bool        overlap = true;   // the dit may render while the lm still writes, off when both do not fit at once
    int         slot    = 0;      // the lm slot this song samples in, songs in other slots share its decodes
    bool        master  = false;
    bool        music   = true;
    bool        render  = true;   // false returns the music tokens without making audio
    bool        latents = false;  // also return the dit's latent
    float       dehiss  = 0.0f;   // hissyfilter strength on the finished song, 0 is off
    int         draft_text = 7, draft_music = 0;
    bool        draft_guided = true;  // the drafter keeps running when guidance lanes are on
    bool        guidance_within = false;  // guidance picks only among the tokens the plain lane would sample
    double      guidance = 1.0;                      // lm guidance scale, 1 is off
    std::string guidance_null   = "caption";         // negative lane user prompt: input, input_ref or caption (keeps the lyrics)
    std::string guidance_keep   = "meta,score";      // what the negative lane keeps: plan, meta (plan minus caption), score, or none
    std::string guidance_exclude;                    // styles to steer away from, they become the negative lane's caption
    std::string guidance_stages = "plan,abc,music";
    double      reference_guidance = 1.0;            // weight of the reference against a lane that never hears it, 1 is plain
    std::string reference_stages   = "plan,abc,music";
    std::string reference_lyrics;                    // the reference's own words, when the song's lyrics were edited away from them
    double      reference_hide = 0.0;                // seconds each side of the matching moment the music stage cannot hear, 0 is off
    std::map<std::string, StageSampling> sampling;
    int stream_first = 256, stream_hop = 512, stream_hold = 256;  // render_feed windows in frames, hold is the tail that waits for the next window
    std::function<bool(std::vector<int> &)> feed;  // render_feed pulls music tokens from here, blocks for more, false once the song is done
};

struct SongResult {
    std::string        plan, abc;
    std::map<std::string, std::string> metadata;
    double             duration_seconds = 0;
    std::string        caption_used, language;
    std::vector<int>   music_tokens;
    std::vector<float> pcm;  // interleaved stereo at 48 kHz
    std::vector<float> latent;  // what the dit wrote, rows of 128 at 25 a second
    double             audio_offset = 0;  // repaints return only the window around the new part, this is where it starts
    int                plan_attempts = 1;
    std::vector<std::string> warnings;
};

struct SongCallbacks {
    std::function<void(const std::string & stage, int done, int total)> progress;
    std::function<void(const std::string & plan, const std::map<std::string, std::string> & meta)> planned;
    std::function<void(const std::string & abc)>                         scored;
    std::function<void(const float * pcm, size_t frames)>                 audio;  // stereo frames published in order
    std::function<bool()>                                                 cancelled;
    std::function<void()>                                                 lm_finished;  // the song needs nothing more from the lm
    // renders the music tokens in place of the dit, pull blocks for new ones and returns false once the song is written
    std::function<void(const std::string & score, const std::function<bool(std::vector<int> &)> & pull, const std::function<void(const float *, size_t)> & audio)> outside;
};

std::map<std::string, StageSampling> default_sampling();
std::string completed_abc_prefix(const std::string & text);
std::map<std::string, std::string> score_metas(const std::string & abc);
std::string plan_caption(const std::string & caption);  // folded the way the plans were dumped
std::map<std::string, std::string> read_plan(const std::string & plan);
std::string chat_prompt(const std::string & user);
std::string user_lyrics(const std::string & lyrics);  // "# Lyric\n..." the way the user turn writes it

// songs rendering at once take turns a window at a time, in the order they asked
class Turns {
  public:
    void take();
    void give();

  private:
    std::mutex              mu_;
    std::condition_variable cv_;
    uint64_t                next_ = 0, serving_ = 0;
};

class Engine {
  public:
    Engine(Lm & lm, Audio & audio);
    // throws std::runtime_error, "cancelled" when the callbacks asked to stop, safe to call from several threads with different slots
    SongResult run(const SongRequest & req, const SongCallbacks & cb);
    // renders music tokens written somewhere else as they arrive, needs req.plan and req.feed, never touches the lm weights
    SongResult render_feed(const SongRequest & req, const SongCallbacks & cb);

  private:
    Lm &    lm_;
    Audio & audio_;
    Turns   turns_;
    int     first_ = -1, last_ = -1, think_ = -1, eos_ = -1;
    std::vector<int> stops_;
};

}  // namespace flash
