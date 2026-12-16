#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace yue2::sheetsage {

enum class TokenType {
    Pad,
    Sos,
    Eos,
    Out,
    Prompt,
    SubbeatShift,
    Time,
    Meter,
    EighthPosition,
    Structure,
    Key,
    ChordMajmin,
    ChordFull,
    Pitch,
    Duration,
    ChordBass,
    ChordDetail,
    KeyMode,
    Swing,
    Invalid,
};

enum class Field { Timestamp = 0, Rhythm, Structure, Key, Chord, Melody, None };

// Fixed token layout of the v1 SheetSage2 schema (31678 tokens for a 300 s window at 100 Hz).
struct Vocab {
    static constexpr int PAD = 0, SOS = 1, EOS = 2, OUT = 3;
    static constexpr int PROMPT_CAPACITY   = 256;
    static constexpr int MAX_SUBBEAT_SHIFT = 256;
    static constexpr int N_EIGHTH          = 256;
    static constexpr int N_PITCH           = 256;
    static constexpr int N_KEY             = 24;

    int    time_hz       = 100;
    double window_seconds = 300.0;
    int    n_time        = 30000;
    int    prompt_start  = 4;
    int    shift_start   = 0;
    int    time_start    = 0;
    int    meter_start   = 0;
    int    eighth_start  = 0;
    int    structure_start = 0;
    int    key_start     = 0;
    int    majmin_start  = 0;
    int    full_start    = 0;
    int    pitch_start   = 0;
    int    duration_start = 0;
    int    bass_start    = 0;
    int    detail_start  = 0;
    int    key_mode_start = 0;
    int    swing_start   = 0;
    int    n_tokens      = 0;

    std::vector<std::string>         detail_qualities;  // the refined decoder's root x quality chords, empty on stock sheetsage2
    std::vector<std::string>         prompts;
    std::vector<std::string>         structure_labels;
    std::vector<std::string>         full_chord_labels;
    std::vector<std::string>         majmin_labels;
    std::vector<int>                 duration_templates;
    std::vector<std::pair<int, int>> meters;

    void build(double window_seconds, int time_hz, std::vector<std::string> prompts, std::vector<std::string> structures,
               std::vector<std::string> full_chords, std::vector<int> durations, std::vector<std::string> details = {});

    bool      refined() const { return !detail_qualities.empty(); }
    int       no_chord() const { return 12 * (int) detail_qualities.size(); }
    TokenType type(int token) const;
    Field     field(TokenType type) const;
    Field     prompt_field(int token) const;
    int       prompt_id(const std::string & name) const;  // -1 when unknown

    std::vector<int> prompt_prefix(const std::vector<std::string> & names) const;
    std::vector<int> shift_tokens(int shift) const;
    int              time_token(double seconds) const;
    double           token_seconds(int token) const { return (token - time_start) / (double) time_hz; }
    int              duration_steps(int bin) const { return duration_templates[(size_t) bin]; }
    std::string      key_label(int token) const;
    std::string      chord_label(const std::vector<int> & tokens) const;
    std::string      describe(int token) const;
};

extern const char * const CHROMATIC_SHARPS[12];

}  // namespace yue2::sheetsage
