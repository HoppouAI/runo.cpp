#pragma once

#include <string>
#include <utility>
#include <vector>

namespace yue2::sheetsage {

constexpr int SUBBEAT_DIVISION = 4;

struct BeatEvent {
    double time               = 0.0;
    int    beat_id            = 1;
    int    declared_numerator = 4;
    int    denominator        = 4;
};

struct Measure {
    int  index       = 0;
    int  start_beat  = 0;
    int  end_beat    = 0;
    int  numerator   = 0;
    int  denominator = 4;
    bool pickup      = false;
    bool partial     = false;
    bool inferred    = false;
    int  notated_numerator   = 0;  // 0 = same as numerator
    int  notated_denominator = 0;
    bool pad_before  = false;

    int start_t() const { return start_beat * SUBBEAT_DIVISION; }
    int end_t() const { return end_beat * SUBBEAT_DIVISION; }
    int abc_numerator() const { return notated_numerator ? notated_numerator : numerator; }
    int abc_denominator() const { return notated_denominator ? notated_denominator : denominator; }
};

struct Interval {
    double      start = 0.0;
    double      end   = 0.0;
    std::string label;
};

struct MidiNote {
    double start = 0.0;
    double end   = 0.0;
    int    pitch = 0;
    int    track = 0;  // 0 vocal, 1 instrumental
};

struct MeasureGroup {
    std::vector<Measure>     measures;
    std::vector<std::string> structure_labels;
    bool                     meter_changed = false;
    bool                     key_changed   = false;
};

struct AbcScore {
    std::vector<BeatEvent>        beats;
    std::vector<Measure>          measures;
    std::vector<double>           subbeat_times;
    std::vector<double>           subbeat_quarters;
    std::vector<int>              subbeat_denominators;
    std::vector<std::string>      key_arr;
    std::vector<std::string>      chord_arr;
    std::vector<std::pair<int, std::string>> structure_events;
    std::vector<int>              voice_arrs[2];  // 0 = Vocal, 1 = Ins, values pitch*2+2 (sustain) / +3 (onset)
    std::vector<std::string>      diagnostics;
};

// Builds the quantized score. Errors are reported through err and mirror the reference messages.
bool build_abc_score(const std::vector<MidiNote> & notes, const std::vector<BeatEvent> & beats, const std::vector<Interval> & chords,
                     const std::vector<Interval> & keys, const std::vector<Interval> & structures, bool melody_only, AbcScore & out,
                     std::string * err);

bool        score_to_abc(const AbcScore & score, std::string & text, std::string * err);
bool        chord_symbol_to_abc(const std::string & chord, std::string & out, std::string * err);  // out empty for no chord
bool        key_symbol_to_abc(const std::string & key, std::string & out, std::string * err);
bool        key_accidentals(const std::string & key, int out[7], std::string * err);
std::string note_to_abc(int note, const int key_acc[7], int measure_acc[7], std::string * err);
std::vector<MeasureGroup> measure_groups(const AbcScore & score);
double                    estimate_tempo(const AbcScore & score);

}  // namespace yue2::sheetsage
