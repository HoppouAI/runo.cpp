#include "sheetsage/spelling.h"

#include <algorithm>
#include <cstdlib>
#include <utility>

namespace yue2::sheetsage {

namespace {

struct Tone {
    int letter, offset;
};

const int          FIFTH_OF_LETTER[7]    = { 1, 3, 5, 0, 2, 4, 6 };
const int          MAJOR_SCALE_FIFTHS[7] = { 0, 2, 4, -1, 1, 3, 5 };
const int          LETTER_SEMITONE[7]    = { 0, 2, 4, 5, 7, 9, 11 };
const char         LETTER_NAMES[]        = "CDEFGAB";
const char * const MODE_NAMES[7]         = { "major", "dorian", "phrygian", "lydian", "mixolydian", "minor", "locrian" };
const int          MODE_STARTS[7]        = { 0, 2, 4, 5, 7, 9, 11 };
const char * const KEY_MAP[7][12]        = {
    { "C", "Db", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B" },
    { "D", "Eb", "E", "F", "F#", "G", "G#", "A", "Bb", "B", "C", "C#" },
    { "E", "F", "F#", "G", "G#", "A", "A#", "B", "C", "C#", "D", "D#" },
    { "F", "Gb", "G", "Ab", "A", "Bb", "B", "C", "Db", "D", "Eb", "E" },
    { "G", "Ab", "A", "Bb", "B", "C", "C#", "D", "Eb", "E", "F", "F#" },
    { "A", "Bb", "B", "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#" },
    { "B", "C", "C#", "D", "D#", "E", "E#", "F#", "G", "G#", "A", "A#" },
};

const std::vector<std::pair<std::string, std::string>> & chord_qualities() {
    static const std::vector<std::pair<std::string, std::string>> table = {
        { "maj", "200010010000" },     { "min", "200100010000" },      { "aug", "200010001000" },        { "dim", "200100100000" },
        { "sus4", "200001010000" },    { "sus4(b7)", "200001010010" }, { "sus4(b7,9)", "201001010010" }, { "sus2", "201000010000" },
        { "7", "200010010010" },       { "maj7", "200010010001" },     { "min7", "200100010010" },       { "minmaj7", "200100010001" },
        { "maj6", "200010010100" },    { "min6", "200100010100" },     { "9", "201010010010" },          { "maj9", "201010010001" },
        { "min9", "201100010010" },    { "7(b9)", "210010010010" },    { "7(#9)", "200110010010" },      { "maj6(9)", "201010010100" },
        { "min6(9)", "201100010100" }, { "maj(9)", "201010010000" },   { "min(9)", "201100010000" },     { "maj(11)", "200011010001" },
        { "min(11)", "200101010001" }, { "11", "201011010010" },       { "maj9(11)", "201011010001" },   { "min11", "201101010010" },
        { "13", "201011010110" },      { "maj13", "201011010101" },    { "min13", "201101010110" },      { "dim7", "200100100100" },
        { "hdim7", "200100100010" },
    };
    return table;
}

// scale degree and accidental of every chord tone, relative to the root's own major scale
bool quality_tones(const std::string & quality, std::vector<Tone> & tones) {
    static const Tone plain[12] = { { 0, 0 }, { 1, -1 }, { 1, 0 }, { 2, -1 }, { 2, 0 }, { 3, 0 }, { 4, -1 }, { 4, 0 }, { 4, 1 }, { 5, 0 }, { 6, -1 }, { 6, 0 } };
    for (const auto & [name, chroma] : chord_qualities()) {
        if (name != quality) continue;
        tones.clear();
        for (int i = 0; i < 12; i++) {
            if (chroma[(size_t) i] == '0') continue;
            if (i == 3 && quality.find("#9") != std::string::npos) tones.push_back({ 1, 1 });
            else if (i == 9 && quality.find("dim7") != std::string::npos) tones.push_back({ 6, -2 });
            else tones.push_back(plain[i]);
        }
        return true;
    }
    return false;
}

int floor_div(int a, int b) {
    return a >= 0 ? a / b : -((-a + b - 1) / b);
}

int mode_index(const std::string & mode) {
    for (int m = 0; m < 7; m++) {
        if (mode == MODE_NAMES[m]) return m;
    }
    return -1;
}

double spelling_cost(const Tone & root, const std::vector<Tone> & tones, const Tone & key) {
    const int key_pos  = FIFTH_OF_LETTER[key.letter] + key.offset * 7;
    const int root_pos = FIFTH_OF_LETTER[root.letter] + root.offset * 7;
    double    total = 0, first = 0;
    for (size_t i = 0; i < tones.size(); i++) {
        const int letter = (root.letter + tones[i].letter) % 7;
        const int pos    = root_pos + MAJOR_SCALE_FIFTHS[tones[i].letter] + tones[i].offset * 7;
        const int offset = floor_div(pos - FIFTH_OF_LETTER[letter], 7);
        const int cost   = std::max(0, std::abs(FIFTH_OF_LETTER[letter] + offset * 7 - (key_pos + 2)) - 3);
        total += cost;
        if (i == 0) first = cost;
    }
    return total + first;
}

}  // namespace

int pitch_class(const std::string & name) {
    const size_t letter = name.empty() ? std::string::npos : std::string(LETTER_NAMES).find(name[0]);
    if (letter == std::string::npos) return 0;
    int pc = LETTER_SEMITONE[letter];
    for (size_t i = 1; i < name.size(); i++) pc += name[i] == '#' ? 1 : name[i] == 'b' ? -1 : 0;
    return (pc % 12 + 12) % 12;
}

// the tonal spelling the upstream labeler uses, Db major and not C# major
std::string normalize_key_name(const std::string & key) {
    const size_t colon = key.find(':');
    if (colon == std::string::npos) return key;
    const std::string mode = key.substr(colon + 1);
    const int         m    = mode_index(mode);
    if (m < 0) return key;
    const int scale = ((pitch_class(key.substr(0, colon)) - MODE_STARTS[m]) % 12 + 12) % 12;
    return std::string(KEY_MAP[m][scale]) + ":" + mode;
}

// respell a chord root for the key it sits in, quality and inversion stay as decoded
std::string correct_chord_spelling(const std::string & label, const std::string & key_name) {
    if (label == "N" || label == "X") return label;
    const size_t key_colon = key_name.find(':'), colon = label.find(':');
    if (key_colon == std::string::npos || colon == std::string::npos) return label;
    const int mode = mode_index(key_name.substr(key_colon + 1));
    if (mode < 0) return label;
    const std::string tonic = KEY_MAP[0][((pitch_class(key_name.substr(0, key_colon)) - MODE_STARTS[mode]) % 12 + 12) % 12];
    Tone              key{ (int) std::string(LETTER_NAMES).find(tonic[0]), 0 };
    for (size_t i = 1; i < tonic.size(); i++) key.offset += tonic[i] == '#' ? 1 : -1;
    const size_t      slash     = label.find('/');
    const std::string inversion = slash == std::string::npos ? "" : label.substr(slash);
    const std::string quality   = label.substr(colon + 1, slash == std::string::npos ? std::string::npos : slash - colon - 1);
    std::vector<Tone> tones;
    if (!quality_tones(quality, tones)) return label;
    const int root_semitone = pitch_class(label.substr(0, colon));
    Tone      best{ 0, 0 };
    double    best_cost = 0;
    for (int letter = 0; letter < 7; letter++) {
        const Tone   root{ letter, ((root_semitone - LETTER_SEMITONE[letter] + 6) % 12 + 12) % 12 - 6 };
        const double cost = spelling_cost(root, tones, key);
        if (letter == 0 || cost < best_cost) {
            best      = root;
            best_cost = cost;
        }
    }
    return std::string(1, LETTER_NAMES[best.letter]) + std::string((size_t) std::abs(best.offset), best.offset < 0 ? 'b' : '#') + ":" + quality + inversion;
}

// a power chord has no third, the score gets the triad the key has on that root
std::string power_chord_triad(const std::string & label, const std::string & key_name) {
    const size_t colon = label.find(':'), slash = label.find('/');
    if (colon == std::string::npos || label.substr(colon + 1, slash == std::string::npos ? std::string::npos : slash - colon - 1) != "5") return label;
    const size_t key_colon = key_name.find(':');
    const bool   minor     = key_colon != std::string::npos && key_name.substr(key_colon + 1) == "minor";
    const int    degree    = key_colon == std::string::npos ? 0 : ((pitch_class(label.substr(0, colon)) - pitch_class(key_name.substr(0, key_colon))) % 12 + 12) % 12;
    static const bool major_in_major[12] = { true, true, false, true, false, true, true, true, true, false, true, false };
    static const bool major_in_minor[12] = { false, true, false, true, true, false, true, false, true, true, true, false };
    const bool major = key_colon == std::string::npos || (minor ? major_in_minor : major_in_major)[degree];
    return label.substr(0, colon) + (major ? ":maj" : ":min") + (slash == std::string::npos ? "" : label.substr(slash));
}

// the key in force at each chord's midpoint decides its spelling
std::vector<Interval> correct_chord_rows(std::vector<Interval> chords, const std::vector<Interval> & keys) {
    for (Interval & chord : chords) {
        const double mid = (chord.start + chord.end) / 2.0;
        size_t       at  = 0;
        while (at + 1 < keys.size() && keys[at].end < mid) at++;
        chord.label = power_chord_triad(chord.label, keys.empty() ? "" : keys[at].label);
        if (!keys.empty()) chord.label = correct_chord_spelling(chord.label, keys[at].label);
    }
    return chords;
}

}  // namespace yue2::sheetsage
