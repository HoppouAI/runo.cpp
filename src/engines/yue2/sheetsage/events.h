#pragma once

#include "sheetsage/vocab.h"

#include <functional>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace yue2::sheetsage {

struct Note {
    int    pitch          = 0;
    int    track          = 0;
    int    duration_bin   = 0;
    int    duration_steps = 1;
    double end_time       = 0.0;  // absolute seconds, set once the event is stitched
};

// One decoded event: a subbeat position plus the tokens of each field it carries.
struct Event {
    int                            subbeat = 0;
    std::map<Field, std::vector<int>> tokens;

    // stitched bookkeeping
    double time           = -1.0;
    int    window_index   = 0;
    double window_start   = 0.0;
    int    source_subbeat = 0;
    int    global_subbeat = 0;
    std::vector<Note> notes;  // decoded melody with end times

    bool has(Field f) const { return tokens.count(f) != 0; }
};

struct Decoded {
    std::vector<std::string> prompts;
    std::vector<Event>       events;
    bool                     has_eos = false;
};

// Grammar that constrains greedy decoding to well formed event sequences.
class GrammarState {
  public:
    explicit GrammarState(const Vocab & vocab) : v_(vocab) {}
    void allowed(std::vector<uint8_t> & mask) const;  // mask.size() == n_tokens, 1 = allowed
    bool update(int token);                            // true when eos

  private:
  public:
    enum class Incomplete { None, RhythmAfterMeter, MelodyAfterPitch, ChordAfterBass };
    Incomplete incomplete() const { return incomplete_; }

  private:
    const Vocab & v_;
    int           payload_count_    = 0;
    int           last_field_index_ = -1;
    int           shift_run_        = 0;
    bool          in_shift_         = true;
    Incomplete    incomplete_       = Incomplete::None;
};

bool decode_sequence(const Vocab & vocab, const std::vector<int> & tokens, bool strict, Decoded & out, std::string * err);
bool decode_generated(const Vocab & vocab, const std::vector<int> & tokens, Decoded & out, std::string * warning, std::string * err);
std::vector<int> encode_decoded(const Vocab & vocab, const Decoded & decoded);
void             refresh_notes(const Vocab & vocab, Event & event);

// subbeat -> local seconds, anchored on the timestamps decoded in a window
std::function<double(double)> event_time_map(const Decoded & decoded, const Vocab & vocab, double target_seconds);

std::vector<Event> stitch_window(const Decoded & decoded, const Vocab & vocab, const std::function<double(double)> & lookup,
                                 double window_start, double accept_start, double accept_end, double song_duration, int window_index,
                                 int global_subbeat_base);

struct PrefixResult {
    bool             found = false;
    std::vector<int> tokens;
    int              base_subbeat = 0;
};

// timestamps come out relative to origin, the start of the window being decoded
PrefixResult build_overlap_prefix(const std::vector<Event> & stitched, const Vocab & vocab, const std::vector<std::string> & prompts,
                                  double window_start, double prefix_end, double origin);

}  // namespace yue2::sheetsage
