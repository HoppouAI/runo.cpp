#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

struct llama_model;

namespace flash {

struct LmOptions {
    std::string model, drafter;
    std::string device;  // ggml device name, empty keeps the first gpu
    int         context    = 24576;
    int         gpu_layers = 999;
    int         threads    = -1;
    int         batch      = 512;  // prompt tokens per pass
    int         slots      = 1;    // songs that can sample at once, their steps share one decode
    bool        vocab_only = false;
    bool        blend      = true;  // loras go into the weights, off runs them next to the weights on every token
};

// one stage's sampling rule, same fields as the acemusic-lm sample command
struct Recipe {
    uint64_t         seed = 0;
    int              limit = 0, top_k = 0, window = 0, history = 0;
    double           temperature = 1.0, top_p = 1.0, penalty = 1.0;
    int32_t          allow_first = -1, allow_last = -1, block_first = -1, block_last = -1;
    int              draft = 0;
    bool             guide_within = false;  // guidance only reweights the tokens the plain lane would sample from
    size_t           opening = 0;           // tokens at the start other songs and retries share, read once and kept
    std::vector<int> stops;
};

// a negative lane for guidance, the output moves away from it by scale - 1
struct Lane {
    std::vector<int> ids;
    double           scale = 1.0;
    const double *   live  = nullptr;  // read before every token when set, the caller changes it from on_token
    size_t           opening = 0;      // same as the recipe's
};

// the music stage cannot see the reference frames within frames of the spot that lines up in time, 0 is off
struct ReferenceHide {
    int frames   = 0;
    int expected = 0;  // music frames the stage is planned to write
    int first = -1, last = -1;  // music token id range
};

enum class SampleEnd { Stop, Length, Paused, Halted };

struct SampleResult {
    SampleEnd end     = SampleEnd::Length;
    int       stop_id = -1;
};

// token callback returns false to halt the stage at the next safe point
using TokenFn  = std::function<bool(int token, const std::string & piece)>;
using CancelFn = std::function<bool()>;

class Lm {
  public:
    Lm();
    ~Lm();
    bool load(const LmOptions & opts, std::string * err);
    bool             loaded() const;
    bool             ensure(std::string * err);  // loads the weights again after unload
    void             unload();                   // drops the weights, tokenizing still works
    size_t           weight_bytes() const;       // rough vram the weights, kv and buffers take
    bool             on_gpu() const;
    llama_model *    model() const;  // the loaded weights for a second context like the audio tokenizer, null when unloaded
    const std::string & model_path() const;
    std::function<void(size_t bytes)> before_load;  // runs before the weights load, the owner makes room
    std::vector<int> tokenize(const std::string & text) const;
    std::string      detokenize(const std::vector<int> & ids) const;
    int              token_id(const std::string & token) const;
    int              n_vocab() const;
    std::string      weight_type() const;
    bool             has_drafter() const;
    int              guide_lanes() const;  // how many negative lanes fit next to the prompt
    int              context() const;      // tokens one lane holds
    bool             use_lora(const std::string & path, float scale, std::string * err);  // empty path or scale 0 turns it off
    bool             use_passes(float passes, std::string * err);  // trips through the loop, can be a fraction, 0 is what it loaded with
    int              slots() const;
    int              take_slot();          // waits for a free one
    void             give_slot(int slot);
    void             hide_reference(const ReferenceHide & h, int slot = 0);  // applies to the next sample call
    long long        hidden_cells();  // attention mask cells hidden since the last call
    SampleResult     sample(const Recipe & r, const std::vector<int> & ids, const TokenFn & on_token, const CancelFn & cancelled, const std::vector<Lane> & lanes = {}, int slot = 0);
    // log probability of every token from `from` on, normalized over first..last only (first -1 is the whole vocab), empty when cancelled or failed
    std::vector<float> score(const std::vector<int> & ids, size_t from, int first, int last, const CancelFn & cancelled = {});

  private:
    struct Impl;
    std::unique_ptr<Impl> d;
};

}  // namespace flash
