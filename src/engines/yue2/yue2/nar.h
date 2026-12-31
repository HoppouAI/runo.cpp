#pragma once

#include "yue2/engine.h"

#include <functional>
#include <string>
#include <vector>

namespace yue2 {

using ProgressFn = std::function<void(int completed, int total)>;

struct NarOptions {
    int                        steps     = 32;
    int                        context   = 24576;
    const std::vector<float> * init      = nullptr;  // [frames, latent_dim] source latents, the ode starts from them noised to t0
    float                      t0        = 1.0f;
    bool                       text_only = false;  // renderer only hears the text prefix, codec tokens stay out of its view
    int                        frames    = 0;      // song length when there are no codec tokens
    const std::vector<int32_t> * src_prefix = nullptr;  // flow edit, the source song's own prompt
    float                        edit_to    = 0.0f;     // flow edit hands over to plain target sampling below this t
    int                          chunk      = 0;        // render in pieces of this many frames, like a stream would, 0 = whole song
    int                          overlap    = 25;       // frames of the previous piece held fixed at the start of the next one
    bool                         soft       = true;     // the hold fades out across the overlap instead of letting go at once
    int                          lookahead  = 0;        // frames past each piece it also renders and drops, so its tail has context
    bool                         er_sde     = false;    // stochastic er sde solver instead of the midpoint ode, one forward per step
    int                          cache      = 2;        // kv cache the pieces render in, streams running together each get their own
    const std::vector<int32_t> * ref_codec   = nullptr;  // real audio held in front of a piece so its sound carries over
    const std::vector<float> *   ref_latents = nullptr;  // [ref frames, latent_dim], pinned the whole way
    bool                         ref_every   = false;    // every piece hears the reference, not just the first one
};

// renders codec tokens piece by piece as they arrive, each piece crossfades into the one before it
class PieceRenderer {
  public:
    PieceRenderer(MotEngine & engine, const std::vector<int32_t> & prefix, const NarOptions & options, uint64_t seed);

    // renders every full piece the codec so far allows, and the rest too when final is set, limit caps the pieces per call
    bool feed(const std::vector<int32_t> & codec, bool final, const CancelFn & cancelled, std::string * err, int limit = 0);

    // gives the kv cache back, the next piece fills it again
    void forget() {
        engine_.free_cache(options_.cache);
        primed_ = false;
    }

    int                        next() const { return next_; }        // first frame of the next piece
    int                        needed() const { return next_ + size_ + look_; }  // codec frames before the next piece can render
    int                        settled() const { return settled_; }  // frames no later piece will touch
    int                        piece_frames() const { return size_; }
    const std::vector<float> & latents() const { return latents_; }
    void                       set_progress(ProgressFn progress, int expected_frames);

  private:
    bool render(const std::vector<int32_t> & codec, int begin, int end, const CancelFn & cancelled, std::string * err);

    MotEngine &                  engine_;
    const std::vector<int32_t> & prefix_;
    NarOptions                   options_;
    Rng                          rng_;
    Rng                          sde_rng_;
    std::vector<float>           noise_;
    std::vector<float>           ref_noise_;
    std::vector<float>           latents_;
    ProgressFn                   progress_;
    int                          latent_  = 0;
    int                          size_    = 0;
    int                          held_n_  = 0;
    int                          look_    = 0;
    int                          next_    = 0;
    int                          settled_ = 0;
    int                          steps_done_  = 0;
    int                          steps_total_ = 0;
    bool                         primed_  = false;
    float                        shift_   = 1.0f;
};

// flow matching over the codec tokens, one ar prefill per context chunk, output is [frames, latent_dim]
bool nar_synthesize(MotEngine & engine, const std::vector<int32_t> & prefix, const std::vector<int32_t> & codec, uint64_t seed,
                    const NarOptions & options, const CancelFn & cancelled, const ProgressFn & progress, std::vector<float> & latents,
                    std::string * err);

}  // namespace yue2
