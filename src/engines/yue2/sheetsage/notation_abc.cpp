#include "sheetsage/notation.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <numeric>

namespace yue2::sheetsage {

namespace {

const std::map<std::string, std::string> QUALITY_TO_ABC = {
    { "maj", "" },        { "min", "m" },     { "dim", "dim" },   { "aug", "aug" },      { "7", "7" },        { "maj7", "maj7" },
    { "min7", "m7" },     { "dim7", "dim7" }, { "hdim7", "m7b5" }, { "sus4", "sus4" },   { "sus2", "sus2" },  { "maj6", "6" },
    { "min6", "m6" },     { "sus4(b7)", "7sus4" }, { "minmaj7", "m(maj7)" },
};

const char * const LETTERS         = "CDEFGAB";
const int          NATURAL_PC[7]   = { 0, 2, 4, 5, 7, 9, 11 };
const char * const SHARP_NAMES[12] = { "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B" };
const char * const FLAT_NAMES[12]  = { "C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B" };

const std::map<std::string, int> KEY_SIGNATURES = {
    { "C", 0 },   { "G", 1 },   { "D", 2 },   { "A", 3 },    { "E", 4 },    { "B", 5 },    { "F#", 6 },  { "C#", 7 },
    { "F", -1 },  { "Bb", -2 }, { "Eb", -3 }, { "Ab", -4 },  { "Db", -5 },  { "Gb", -6 },  { "Cb", -7 },
    { "Am", 0 },  { "Em", 1 },  { "Bm", 2 },  { "F#m", 3 },  { "C#m", 4 },  { "G#m", 5 },  { "D#m", 6 }, { "A#m", 7 },
    { "Dm", -1 }, { "Gm", -2 }, { "Cm", -3 }, { "Fm", -4 },  { "Bbm", -5 }, { "Ebm", -6 }, { "Abm", -7 },
};

const char * const KEY_RELATIVE_NAMES[15][12] = {
    { "C", "Db", "D", "Eb", "Fb", "F", "Gb", "G", "Ab", "Bbb", "Bb", "Cb" },
    { "C", "Db", "D", "Eb", "Fb", "F", "Gb", "G", "Ab", "A", "Bb", "Cb" },
    { "C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "Cb" },
    { "C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B" },
    { "C", "Db", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B" },
    { "C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B" },
    { "C", "C#", "D", "Eb", "E", "F", "F#", "G", "G#", "A", "Bb", "B" },
    { "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "Bb", "B" },
    { "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B" },
    { "C", "C#", "D", "D#", "E", "E#", "F#", "G", "G#", "A", "A#", "B" },
    { "B#", "C#", "D", "D#", "E", "E#", "F#", "G", "G#", "A", "A#", "B" },
    { "B#", "C#", "D", "D#", "E", "E#", "F#", "F##", "G#", "A", "A#", "B" },
    { "B#", "C#", "C##", "D#", "E", "E#", "F#", "F##", "G#", "A", "A#", "B" },
    { "B#", "C#", "C##", "D#", "E", "E#", "F#", "F##", "G#", "G##", "A#", "B" },
    { "B#", "C#", "C##", "D#", "D##", "E#", "F#", "F##", "G#", "G##", "A#", "B" },
};

bool parse_root(const std::string & root, int & pc, int & letter_index, std::string & accidental, std::string * err) {
    if (root.empty() || root[0] < 'A' || root[0] > 'G') { if (err) *err = "Invalid pitch spelling '" + root + "'"; return false; }
    accidental = root.substr(1);
    bool sharps = accidental.find_first_not_of('#') == std::string::npos, flats = accidental.find_first_not_of('b') == std::string::npos;
    if (accidental.size() > 2 || !(sharps || flats)) { if (err) *err = "Invalid pitch spelling '" + root + "'"; return false; }
    letter_index = (int) (std::string(LETTERS).find(root[0]));
    int offset   = sharps ? (int) accidental.size() : -(int) accidental.size();
    pc           = ((NATURAL_PC[letter_index] + offset) % 12 + 12) % 12;
    return true;
}

bool portable_pitch_name(const std::string & root, bool preserve_double, std::string & out, std::string * err) {
    int pc, li; std::string acc;
    if (!parse_root(root, pc, li, acc, err)) return false;
    out = (preserve_double || acc.size() <= 1) ? root : (acc[0] == '#' ? SHARP_NAMES : FLAT_NAMES)[pc];
    return true;
}

bool bass_degree_to_pitch(const std::string & root, const std::string & degree_text, std::string & out, std::string * err) {
    if (!degree_text.empty() && degree_text[0] >= 'A' && degree_text[0] <= 'G') {
        return portable_pitch_name(degree_text, true, out, err);
    }
    size_t pos = degree_text.find_first_not_of("#b");
    if (pos == std::string::npos || pos > 2) { if (err) *err = "Invalid chord bass degree '" + degree_text + "'"; return false; }
    std::string acc = degree_text.substr(0, pos), num = degree_text.substr(pos);
    if (num.empty() || num.find_first_not_of("0123456789") != std::string::npos) {
        if (err) *err = "Invalid chord bass degree '" + degree_text + "'";
        return false;
    }
    int degree = std::stoi(num);
    if (degree < 1 || degree > 13) { if (err) *err = "Invalid chord bass degree '" + degree_text + "'"; return false; }
    int root_pc, root_li; std::string root_acc;
    if (!parse_root(root, root_pc, root_li, root_acc, err)) return false;
    const int scale[7] = { 0, 2, 4, 5, 7, 9, 11 };
    int interval = scale[(degree - 1) % 7] + 12 * ((degree - 1) / 7);
    interval += (int) std::count(acc.begin(), acc.end(), '#') - (int) std::count(acc.begin(), acc.end(), 'b');
    int target_pc = ((root_pc + interval) % 12 + 12) % 12;
    int target_li = (root_li + degree - 1) % 7;
    int diff      = ((target_pc - NATURAL_PC[target_li] + 6) % 12 + 12) % 12 - 6;
    if (diff >= -2 && diff <= 2) {
        const char * accs[5] = { "bb", "b", "", "#", "##" };
        out = std::string(1, LETTERS[target_li]) + accs[diff + 2];
        return true;
    }
    bool sharp = (root_acc + acc).find('#') != std::string::npos;
    out        = (sharp ? SHARP_NAMES : FLAT_NAMES)[target_pc];
    return true;
}

}  // namespace

bool chord_symbol_to_abc(const std::string & raw, std::string & out, std::string * err) {
    std::string chord = raw;
    chord.erase(0, chord.find_first_not_of(" \t"));
    chord.erase(chord.find_last_not_of(" \t") + 1);
    out.clear();
    if (chord == "N" || chord == "X" || chord == "?") return true;
    size_t colon = chord.find(':');
    if (colon == std::string::npos) { if (err) *err = "Chord '" + chord + "' is missing the ':' quality separator"; return false; }
    std::string root = chord.substr(0, colon), descriptor = chord.substr(colon + 1), quality = descriptor, bass;
    size_t      slash = descriptor.find('/');
    if (slash != std::string::npos) {
        quality = descriptor.substr(0, slash);
        bass    = descriptor.substr(slash + 1);
    }
    auto it = QUALITY_TO_ABC.find(quality);
    if (it == QUALITY_TO_ABC.end()) {
        if (err) *err = "Unsupported chord quality '" + quality + "' in '" + chord + "'; refusing to rewrite it as major";
        return false;
    }
    std::string chord_root;
    if (!portable_pitch_name(root, true, chord_root, err)) return false;
    out = chord_root + it->second;
    if (!bass.empty()) {
        std::string bass_name;
        if (!bass_degree_to_pitch(root, bass, bass_name, err)) return false;
        out += "/" + bass_name;
    }
    return true;
}

bool key_symbol_to_abc(const std::string & raw, std::string & out, std::string * err) {
    std::string key = raw;
    key.erase(0, key.find_first_not_of(" \t"));
    key.erase(key.find_last_not_of(" \t") + 1);
    std::string root, mode;
    size_t      colon = key.find(':');
    if (colon != std::string::npos) {
        root = key.substr(0, colon);
        mode = key.substr(colon + 1);
        if (mode != "major" && mode != "minor") { if (err) *err = "Unsupported key mode '" + mode + "' in '" + key + "'"; return false; }
    } else if (!key.empty() && key.back() == 'm') {
        root = key.substr(0, key.size() - 1);
        mode = "minor";
    } else {
        root = key;
        mode = "major";
    }
    int pc, li; std::string acc;
    if (!parse_root(root, pc, li, acc, err)) return false;
    std::string suffix = mode == "minor" ? "m" : "", name;
    if (!portable_pitch_name(root, false, name, err)) return false;
    std::string candidate = name + suffix;
    if (KEY_SIGNATURES.count(candidate)) { out = candidate; return true; }
    bool flat = acc.find('b') != std::string::npos;
    candidate = std::string((flat ? FLAT_NAMES : SHARP_NAMES)[pc]) + suffix;
    if (!KEY_SIGNATURES.count(candidate)) candidate = std::string((flat ? SHARP_NAMES : FLAT_NAMES)[pc]) + suffix;
    if (!KEY_SIGNATURES.count(candidate)) { if (err) *err = "Cannot encode portable ABC key for '" + key + "'"; return false; }
    out = candidate;
    return true;
}

bool key_accidentals(const std::string & key, int out[7], std::string * err) {
    auto it = KEY_SIGNATURES.find(key);
    if (it == KEY_SIGNATURES.end()) { if (err) *err = "Unsupported ABC key signature '" + key + "'"; return false; }
    int count = it->second;
    std::fill(out, out + 7, 0);
    const char * order = count > 0 ? "FCGDAEB" : "BEADGCF";
    for (int i = 0; i < std::abs(count); i++) {
        out[std::string(LETTERS).find(order[i])] = count > 0 ? 1 : -1;
    }
    return true;
}

std::string note_to_abc(int note, const int key_acc[7], int measure_acc[7], std::string * err) {
    int count = std::accumulate(key_acc, key_acc + 7, 0);
    if (count < -7 || count > 7) { if (err) *err = "Unsupported key signature accidental count " + std::to_string(count); return ""; }
    std::string name = KEY_RELATIVE_NAMES[count + 7][((note % 12) + 12) % 12];
    char        letter = name[0];
    std::string acc    = name.substr(1);
    int         acc_num = acc == "#" ? 1 : acc == "##" ? 2 : acc == "b" ? -1 : acc == "bb" ? -2 : 0;
    int         octave  = (int) std::floor((note - 60) / 12.0);
    if (((note % 12) + 12) % 12 == 11 && acc_num == -1) octave += 1;
    else if (note % 12 == 0 && acc_num == 1) octave -= 1;
    size_t si      = std::string(LETTERS).find(letter);
    int    current = measure_acc[si] == 99 ? key_acc[si] : measure_acc[si];
    std::string text;
    if (current != acc_num) {
        measure_acc[si] = acc_num;
        const char * marks[5] = { "__", "_", "=", "^", "^^" };
        text = marks[acc_num + 2];
    }
    std::string body(1, letter);
    if (octave > 0) {
        body[0] = (char) tolower(letter);
        body += std::string((size_t) (octave - 1), '\'');
    } else if (octave < 0) {
        body += std::string((size_t) (-octave), ',');
    }
    return text + body;
}

}  // namespace yue2::sheetsage
