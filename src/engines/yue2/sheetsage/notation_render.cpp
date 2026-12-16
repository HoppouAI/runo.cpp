#include "sheetsage/notation.h"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace yue2::sheetsage {

namespace {

const int SUPPORTED_UNITS[] = { 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48 };

bool unit_denominator(const AbcScore & score, int & den, std::string * err) {
    long long lcm = 1;
    for (const Measure & m : score.measures) {
        for (int d : { m.denominator * SUBBEAT_DIVISION, m.abc_denominator() * SUBBEAT_DIVISION }) {
            lcm = std::lcm(lcm, (long long) d);
        }
    }
    if (lcm > 1024) { if (err) *err = "Required ABC unit length 1/" + std::to_string(lcm) + " is unreasonably small"; return false; }
    den = (int) lcm;
    return true;
}

int measure_padding(const Measure & m, int den) {
    return m.abc_numerator() * den / m.abc_denominator() - m.numerator * den / m.denominator;
}

bool duration_units(const AbcScore & score, int start_t, int end_t, int den, int & units, std::string * err) {
    units = 0;
    for (int t = start_t; t < end_t; t++) {
        int divisor = score.subbeat_denominators[(size_t) t] * SUBBEAT_DIVISION;
        if (den % divisor) {
            if (err) *err = "ABC L:1/" + std::to_string(den) + " cannot express a 1/" + std::to_string(divisor) + " subbeat exactly";
            return false;
        }
        units += den / divisor;
    }
    return true;
}

bool split_units(int duration, std::vector<int> & out, std::string * err) {
    if (duration <= 0) { if (err) *err = "Cannot serialize non-positive duration " + std::to_string(duration); return false; }
    int remaining = duration;
    while (remaining) {
        if (std::find(std::begin(SUPPORTED_UNITS), std::end(SUPPORTED_UNITS), remaining) != std::end(SUPPORTED_UNITS)) {
            out.push_back(remaining);
            break;
        }
        int chunk = 0;
        for (int v : SUPPORTED_UNITS) {
            if (v < remaining) chunk = std::max(chunk, v);
        }
        if (!chunk) { if (err) *err = "Duration " + std::to_string(duration) + " cannot be split into representable ABC values"; return false; }
        out.push_back(chunk);
        remaining -= chunk;
    }
    return true;
}

bool render_tokens(const std::string & prefix, const std::string & note, int duration, bool tie_out, std::string & out, std::string * err) {
    std::vector<int> chunks;
    if (!split_units(duration, chunks, err)) return false;
    for (size_t i = 0; i < chunks.size(); i++) {
        bool continues = note != "z" && (i + 1 < chunks.size() || tie_out);
        out += (i == 0 ? prefix : "") + note + (chunks[i] == 1 ? "" : std::to_string(chunks[i])) + (continues ? "-" : "");
    }
    return true;
}

bool continues_pitch(int value, int next) {
    return value > 0 && next == (value / 2 - 1) * 2 + 2;
}

bool same_segment(int value, int next) {
    return value == 0 ? next == 0 : next == (value / 2 - 1) * 2 + 2;
}

bool render_measure(const AbcScore & score, int voice_id, const Measure & m, int den, std::string & out, std::string * err) {
    const std::vector<int> & voice = score.voice_arrs[voice_id];
    const bool  show_chords = voice_id == 0;
    int         measure_acc[7], key_acc[7];
    std::fill(measure_acc, measure_acc + 7, 99);
    std::string current_key = score.key_arr[(size_t) m.start_t()];
    if (!key_accidentals(current_key, key_acc, err)) return false;
    int padding = measure_padding(m, den);
    if (padding < 0) { if (err) *err = "Measure " + std::to_string(m.index) + ": notated meter is shorter than its decoded span"; return false; }
    int leading = m.pad_before ? padding : 0, trailing = m.pad_before ? 0 : padding;
    for (int t = m.start_t(); t < m.end_t();) {
        int next_t = m.end_t();
        for (int p = t + 1; p < m.end_t(); p++) {
            if (!same_segment(voice[(size_t) t], voice[(size_t) p])) { next_t = std::min(next_t, p); break; }
        }
        for (int p = t + 1; p < m.end_t(); p++) {
            if (score.key_arr[(size_t) p] != score.key_arr[(size_t) p - 1]) { next_t = std::min(next_t, p); break; }
        }
        if (show_chords) {
            for (int p = t + 1; p < m.end_t(); p++) {
                if (score.chord_arr[(size_t) p] != score.chord_arr[(size_t) p - 1]) { next_t = std::min(next_t, p); break; }
            }
        }
        std::string prefix;
        const std::string & key = score.key_arr[(size_t) t];
        if (t > m.start_t() && key != current_key) {
            current_key = key;
            if (!key_accidentals(current_key, key_acc, err)) return false;
            std::fill(measure_acc, measure_acc + 7, 99);
            prefix += "[K:" + current_key + "]";
        }
        if (show_chords && (t == m.start_t() || score.chord_arr[(size_t) t] != score.chord_arr[(size_t) t - 1])) {
            std::string chord;
            if (!chord_symbol_to_abc(score.chord_arr[(size_t) t], chord, err)) return false;
            if (!chord.empty()) prefix += "\"" + chord + "\"";
        }
        int         value = voice[(size_t) t];
        std::string note  = "z";
        if (value != 0) {
            std::string e;
            note = note_to_abc(value / 2 - 1, key_acc, measure_acc, &e);
            if (!e.empty()) { if (err) *err = e; return false; }
        }
        int duration;
        if (!duration_units(score, t, next_t, den, duration, err)) return false;
        if (t == m.start_t() && leading) {
            if (value == 0 && prefix.empty()) duration += leading;
            else if (!render_tokens("", "z", leading, false, out, err)) return false;
            leading = 0;
        }
        if (value == 0 && next_t == m.end_t() && trailing) {
            duration += trailing;
            trailing = 0;
        }
        if (duration <= 0) { if (err) *err = "Non-positive ABC duration at subbeats " + std::to_string(t) + ":" + std::to_string(next_t); return false; }
        bool tie_out = value > 0 && next_t < (int) voice.size() && continues_pitch(value, voice[(size_t) next_t]);
        if (!render_tokens(prefix, note, duration, tie_out, out, err)) return false;
        t = next_t;
    }
    if (leading) { if (err) *err = "Measure " + std::to_string(m.index) + ": leading rest padding was not serialized"; return false; }
    if (trailing && !render_tokens("", "z", trailing, false, out, err)) return false;
    return true;
}

// true when the bar is nothing but plain rests, so it can be written as Z
bool full_rest(const std::string & bar) {
    if (bar.empty()) return false;
    size_t i = 0;
    while (i < bar.size()) {
        if (bar[i] != 'z') return false;
        i++;
        while (i < bar.size() && isdigit((unsigned char) bar[i])) i++;
        if (i < bar.size() && bar[i] == '-') return false;
    }
    return true;
}

bool render_group(const AbcScore & score, int voice_id, const std::vector<Measure> & measures, int den, std::string & out, std::string * err) {
    std::vector<std::string> bars;
    for (const Measure & m : measures) {
        std::string bar;
        if (!render_measure(score, voice_id, m, den, bar, err)) return false;
        bars.push_back(bar);
    }
    for (size_t i = 0; i < bars.size();) {
        if (!full_rest(bars[i])) {
            out += bars[i] + "|";
            i++;
            continue;
        }
        size_t end = i + 1;
        while (end < bars.size() && full_rest(bars[end])) end++;
        size_t count = end - i;
        out += "Z" + (count > 1 ? std::to_string(count) : "") + "|";
        i = end;
    }
    return true;
}

}  // namespace

bool score_to_abc(const AbcScore & score, std::string & text, std::string * err) {
    int den;
    if (!unit_denominator(score, den, err)) return false;
    double tempo = estimate_tempo(score);
    if (tempo <= 0) { if (err) *err = "Cannot estimate tempo from a zero-duration score"; return false; }
    const Measure & first = score.measures[0];
    text = "X:1\nT:\nM:" + std::to_string(first.abc_numerator()) + "/" + std::to_string(first.abc_denominator()) + "\nL:1/" + std::to_string(den) +
           "\nQ:1/4=" + std::to_string((long long) std::llround(tempo)) + "\nV: Vocal clef=treble name=\"Vocal Melody\" snm=\"Vocal\"\n" +
           "V: Ins clef=treble name=\"Ins Melody\" snm=\"Inst.\"\nK:" + score.key_arr[(size_t) first.start_t()] + "\n";
    for (const MeasureGroup & g : measure_groups(score)) {
        for (const std::string & label : g.structure_labels) text += "% " + label + "\n";
        const Measure & gm = g.measures[0];
        for (int voice = 0; voice < 2; voice++) {
            text += voice == 0 ? "V: Vocal\n" : "V: Ins\n";
            if (g.meter_changed) text += "M:" + std::to_string(gm.abc_numerator()) + "/" + std::to_string(gm.abc_denominator()) + "\n";
            if (g.key_changed) text += "K:" + score.key_arr[(size_t) gm.start_t()] + "\n";
            std::string line;
            if (!render_group(score, voice, g.measures, den, line, err)) return false;
            text += line + "\n";
        }
    }
    return true;
}

}  // namespace yue2::sheetsage
