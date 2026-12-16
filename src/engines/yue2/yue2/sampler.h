#pragma once

#include "common/rng.h"
#include "yue2/protocol.h"

#include <cstdint>
#include <utility>
#include <vector>

namespace yue2 {

enum class Phase { Abc, Semantic };

struct SamplerOptions {
    Sampling sampling;
    Phase    phase      = Phase::Semantic;
    bool     legacy_off = false;  // cot=off keeps three nucleus survivors like the historical run
    const std::vector<int32_t> * steer        = nullptr;  // source codec tokens the semantic stage leans toward
    float                        steer_bonus  = 0.0f;
    int                          steer_window = 0;      // source frames either side of the pointer that get a halving bonus
    bool                         steer_follow = false;  // pointer jumps to the source frame the picked token matched, so timing can stretch
    float                        steer_teacher = 0.0f;  // chance the source token, not the pick, goes back into the history
    int                          steer_topk    = 0;     // only nudge source tokens already in the models own top k, 0 = always
    float                        steer_target  = 0.0f;  // share of source picks to aim for, the bonus moves to hold it, 0 = fixed bonus
    bool                         steer_forward = false; // only the pointer frame and later get the bonus or a follow jump, frames already passed never come back
    int                          steer_run     = 0;     // after this many source frames in a row the bonus rests until the model picks its own token, 0 = no cap
    float                        steer_gain    = 0.5f;  // how fast the target controller moves the bonus each frame
    int                          steer_ema     = 25;    // frames the controller averages the source share over
};

// Mirrors the reference distribution(): vocabulary mask, min tokens, windowed
// repetition penalty, temperature, top-k then top-p, then a multinomial draw.
class Sampler {
  public:
    explicit Sampler(const SamplerOptions & options);

    // logits[i] is the score of token base + i
    int32_t sample(const float * logits, int base, int count, Rng & rng);
    int32_t end_token() const;
    // smallest [first, last) slice of the vocab this phase can ever pick, end token included
    std::pair<int32_t, int32_t> vocab_range() const;
    int     step() const { return step_; }
    const std::vector<int32_t> & history() const { return history_; }

  private:
    struct Candidate {
        int32_t id;
        float   score;
    };

    void gather(const float * logits, int base, int count, std::vector<Candidate> & out) const;
    void penalise(std::vector<Candidate> & candidates) const;

    SamplerOptions       opt_;
    std::vector<int32_t>   history_;
    int                    step_ = 0;
    std::vector<Candidate> cand_, kept_;
    std::vector<float>     heap_;
};

}  // namespace yue2
