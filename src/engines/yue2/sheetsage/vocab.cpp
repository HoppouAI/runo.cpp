#include "sheetsage/vocab.h"

#include "sheetsage/spelling.h"

#include <algorithm>
#include <cmath>

namespace yue2::sheetsage {

const char * const CHROMATIC_SHARPS[12] = { "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B" };

namespace {

const char * const BASS_DEGREES[12] = { "1", "b2", "2", "b3", "3", "4", "b5", "5", "b6", "6", "b7", "7" };

// the score writer knows 15 qualities, so the 62 detailed ones fold onto their triad or seventh
std::string score_quality(const std::string & detail) {
    static const std::pair<const char *, const char *> bases[] = {
        { "", "maj" },       { "m", "min" },      { "5", "5" },         { "-5", "maj" },    { "dim", "dim" },   { "aug", "aug" },
        { "sus2", "sus2" },  { "sus4", "sus4" },  { "6", "maj6" },      { "7", "7" },       { "M7", "maj7" },   { "m6", "min6" },
        { "m7", "min7" },    { "mM7", "minmaj7" }, { "7-5", "7" },      { "m7-5", "hdim7" }, { "aug7", "aug" }, { "augM7", "aug" },
        { "7sus4", "sus4(b7)" }, { "dim7", "dim7" }, { "add9", "maj" }, { "madd9", "min" }, { "69", "maj6" },   { "m69", "min6" },
    };
    const std::string base = detail.substr(0, detail.find('('));
    for (const auto & [from, to] : bases) {
        if (base == from) return to;
    }
    return "maj";
}

}  // namespace

void Vocab::build(double window, int hz, std::vector<std::string> prompt_names, std::vector<std::string> structures,
                  std::vector<std::string> full_chords, std::vector<int> durations, std::vector<std::string> details) {
    detail_qualities   = std::move(details);
    window_seconds     = window;
    time_hz            = hz;
    n_time             = (int) std::lround(window * hz);
    prompts            = std::move(prompt_names);
    structure_labels   = std::move(structures);
    full_chord_labels  = std::move(full_chords);
    duration_templates = std::move(durations);

    majmin_labels.clear();
    majmin_labels.emplace_back("N");
    for (const char * root : CHROMATIC_SHARPS) {
        majmin_labels.push_back(std::string(root) + ":maj");
    }
    for (const char * root : CHROMATIC_SHARPS) {
        majmin_labels.push_back(std::string(root) + ":min");
    }
    meters.clear();
    for (int num = 1; num <= 32; num++) {
        for (int den : { 1, 2, 4, 8, 16, 32 }) {
            meters.emplace_back(num, den);
        }
    }

    prompt_start    = 4;
    shift_start     = prompt_start + PROMPT_CAPACITY;
    time_start      = shift_start + MAX_SUBBEAT_SHIFT + 1;
    meter_start     = time_start + n_time;
    eighth_start    = meter_start + (int) meters.size();
    structure_start = eighth_start + N_EIGHTH;
    key_start       = structure_start + (int) structure_labels.size();
    majmin_start    = key_start + N_KEY;
    full_start      = majmin_start + (int) majmin_labels.size();
    pitch_start     = full_start + (int) full_chord_labels.size();
    duration_start  = pitch_start + N_PITCH;
    n_tokens        = duration_start + (int) duration_templates.size();
    bass_start = detail_start = key_mode_start = swing_start = n_tokens;
    if (refined()) {
        detail_start   = bass_start + 12;
        key_mode_start = detail_start + no_chord() + 1;
        swing_start    = key_mode_start + 9 * 12 + 1;
        n_tokens       = swing_start + 32;
    }
}

TokenType Vocab::type(int t) const {
    if (t == PAD) return TokenType::Pad;
    if (t == SOS) return TokenType::Sos;
    if (t == EOS) return TokenType::Eos;
    if (t == OUT) return TokenType::Out;
    if (t >= prompt_start && t < prompt_start + (int) prompts.size()) return TokenType::Prompt;
    if (t >= shift_start && t < time_start) return TokenType::SubbeatShift;
    if (t >= time_start && t < meter_start) return TokenType::Time;
    if (t >= meter_start && t < eighth_start) return TokenType::Meter;
    if (t >= eighth_start && t < structure_start) return TokenType::EighthPosition;
    if (t >= structure_start && t < key_start) return TokenType::Structure;
    if (t >= key_start && t < majmin_start) return TokenType::Key;
    if (t >= majmin_start && t < full_start) return TokenType::ChordMajmin;
    if (t >= full_start && t < pitch_start) return TokenType::ChordFull;
    if (t >= pitch_start && t < duration_start) return TokenType::Pitch;
    if (t >= duration_start && t < bass_start) return TokenType::Duration;
    if (t >= bass_start && t < detail_start) return TokenType::ChordBass;
    if (t >= detail_start && t < key_mode_start) return TokenType::ChordDetail;
    if (t >= key_mode_start && t < swing_start) return TokenType::KeyMode;
    if (t >= swing_start && t < n_tokens) return TokenType::Swing;
    return TokenType::Invalid;
}

Field Vocab::prompt_field(int token) const {
    static const Field fields[] = { Field::Timestamp, Field::Rhythm, Field::Structure, Field::Key,   Field::Chord,
                                    Field::Chord,     Field::Melody, Field::Melody,    Field::Chord, Field::Key };
    const int id = token - prompt_start;
    return id >= 0 && id < 10 ? fields[id] : Field::None;
}

Field Vocab::field(TokenType type) const {
    switch (type) {
        case TokenType::Time:           return Field::Timestamp;
        case TokenType::Meter:
        case TokenType::EighthPosition: return Field::Rhythm;
        case TokenType::Structure:      return Field::Structure;
        case TokenType::KeyMode:
        case TokenType::Key:            return Field::Key;
        case TokenType::ChordBass:
        case TokenType::ChordDetail:
        case TokenType::ChordMajmin:
        case TokenType::ChordFull:      return Field::Chord;
        case TokenType::Pitch:
        case TokenType::Duration:       return Field::Melody;
        default:                        return Field::None;
    }
}

int Vocab::prompt_id(const std::string & name) const {
    auto it = std::find(prompts.begin(), prompts.end(), name);
    return it == prompts.end() ? -1 : prompt_start + (int) (it - prompts.begin());
}

std::vector<int> Vocab::prompt_prefix(const std::vector<std::string> & names) const {
    std::vector<int> out = { SOS };
    for (const std::string & n : names) {
        out.push_back(prompt_id(n));
    }
    out.push_back(OUT);
    return out;
}

std::vector<int> Vocab::shift_tokens(int shift) const {
    std::vector<int> out;
    while (shift > MAX_SUBBEAT_SHIFT) {
        out.push_back(shift_start + MAX_SUBBEAT_SHIFT);
        shift -= MAX_SUBBEAT_SHIFT;
    }
    out.push_back(shift_start + shift);
    return out;
}

int Vocab::time_token(double seconds) const {
    int id = (int) std::lround(seconds * time_hz);
    id     = std::max(0, std::min(id, n_time - 1));
    return time_start + id;
}

std::string Vocab::key_label(int token) const {
    int id = token - key_start;
    return normalize_key_name(std::string(CHROMATIC_SHARPS[id % 12]) + (id >= 12 ? ":minor" : ":major"));
}

std::string Vocab::chord_label(const std::vector<int> & tokens) const {
    int bass = -1, detail = -1;
    for (int token : tokens) {
        const TokenType kind = type(token);
        if (kind == TokenType::ChordMajmin) return majmin_labels[(size_t) (token - majmin_start)];
        if (kind == TokenType::ChordFull) return full_chord_labels[(size_t) (token - full_start)];
        if (kind == TokenType::ChordBass) bass = token - bass_start;
        if (kind == TokenType::ChordDetail) detail = token - detail_start;
    }
    if (detail < 0 || detail >= no_chord()) return "N";
    const int   root  = detail % 12;
    std::string label = std::string(CHROMATIC_SHARPS[root]) + ":" + score_quality(detail_qualities[(size_t) (detail / 12)]);
    const int   interval = bass < 0 ? 0 : ((bass - root) % 12 + 12) % 12;
    return interval ? label + "/" + BASS_DEGREES[interval] : label;
}

std::string Vocab::describe(int t) const {
    switch (type(t)) {
        case TokenType::Prompt:         return "<|" + prompts[(size_t) (t - prompt_start)] + "|>";
        case TokenType::SubbeatShift:   return "<subbeat_shift_" + std::to_string(t - shift_start) + ">";
        case TokenType::Time: {
            char buf[48];
            snprintf(buf, sizeof(buf), "<time_%.2fs>", token_seconds(t));
            return buf;
        }
        case TokenType::Meter: {
            auto m = meters[(size_t) (t - meter_start)];
            return "<meter_" + std::to_string(m.first) + "/" + std::to_string(m.second) + ">";
        }
        case TokenType::EighthPosition: return "<eighth_pos_" + std::to_string(t - eighth_start) + ">";
        case TokenType::Structure:      return "<structure_" + structure_labels[(size_t) (t - structure_start)] + ">";
        case TokenType::Key:            return "<key_" + key_label(t) + ">";
        case TokenType::ChordMajmin:    return "<chord_majmin_" + chord_label({ t }) + ">";
        case TokenType::ChordFull:      return "<chord_full_" + chord_label({ t }) + ">";
        case TokenType::ChordBass:      return "<chord_bass_" + std::string(CHROMATIC_SHARPS[t - bass_start]) + ">";
        case TokenType::ChordDetail:
            return t - detail_start >= no_chord() ? "<chord_detail_N>" : "<chord_detail_" + std::string(CHROMATIC_SHARPS[(t - detail_start) % 12]) + detail_qualities[(size_t) ((t - detail_start) / 12)] + ">";
        case TokenType::KeyMode:        return "<key_mode_" + std::to_string(t - key_mode_start) + ">";
        case TokenType::Swing:          return "<swing_" + std::to_string(t - swing_start) + ">";
        case TokenType::Pitch: {
            int p = t - pitch_start;
            return "<pitch_" + std::to_string(p % 128) + "_track_" + std::to_string(p >= 128 ? 1 : 0) + ">";
        }
        case TokenType::Duration:       return "<duration_" + std::to_string(t - duration_start) + ">";
        case TokenType::Pad:            return "<|pad|>";
        case TokenType::Sos:            return "<|sos|>";
        case TokenType::Eos:            return "<|eos|>";
        case TokenType::Out:            return "<|out|>";
        default:                        return "<|invalid|>";
    }
}

}  // namespace yue2::sheetsage
