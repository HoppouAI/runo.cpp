#include "sheetsage/notation.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <set>

namespace yue2::sheetsage {

namespace {

int mode_first_tiebreak(const std::vector<int> & values) {
    std::map<int, int> counts;
    for (int v : values) counts[v]++;
    int best = 0;
    for (auto & kv : counts) best = std::max(best, kv.second);
    for (int v : values) {
        if (counts[v] == best) return v;
    }
    return values.front();
}

std::string list_text(const std::vector<int> & v) {
    std::string s = "[";
    for (size_t i = 0; i < v.size(); i++) s += (i ? ", " : "") + std::to_string(v[i]);
    return s + "]";
}

bool validate_beats(const std::vector<BeatEvent> & beats, std::string * err) {
    for (size_t i = 0; i < beats.size(); i++) {
        const BeatEvent & b = beats[i];
        if (b.beat_id < 1) { if (err) *err = "beats:" + std::to_string(i + 1) + ": beat ID must be positive"; return false; }
        if (b.declared_numerator < 1) { if (err) *err = "beats:" + std::to_string(i + 1) + ": meter numerator must be positive"; return false; }
        if (b.denominator < 1 || (b.denominator & (b.denominator - 1))) {
            if (err) *err = "beats:" + std::to_string(i + 1) + ": meter denominator must be a positive power of two";
            return false;
        }
        if (i > 0 && b.time <= beats[i - 1].time) {
            if (err) *err = "beats:" + std::to_string(i + 1) + ": beat times must be strictly increasing";
            return false;
        }
    }
    if (beats.size() < 2) { if (err) *err = "beats: at least two beat events are required"; return false; }
    return true;
}

bool validate_intervals(const std::vector<Interval> & rows, const char * name, std::string * err) {
    for (size_t i = 0; i < rows.size(); i++) {
        if (rows[i].end <= rows[i].start) {
            if (err) *err = std::string(name) + ":" + std::to_string(i + 1) + ": " + name + " end must be after start";
            return false;
        }
        if (i > 0 && rows[i].start < rows[i - 1].end - 1e-6) {
            if (err) *err = std::string(name) + ":" + std::to_string(i + 1) + ": overlapping " + name + " intervals";
            return false;
        }
    }
    return true;
}

bool infer_measures(const std::vector<BeatEvent> & beats, std::vector<Measure> & measures, std::vector<std::string> & diag, std::string * err) {
    std::vector<int> downbeats;
    for (size_t i = 0; i < beats.size(); i++) {
        if (beats[i].beat_id == 1) downbeats.push_back((int) i);
    }
    if (downbeats.empty()) { if (err) *err = "No downbeat (beat ID 1) exists in the beat lab"; return false; }
    struct Span { int start, end; bool pickup, partial; };
    std::vector<Span> spans;
    if (downbeats[0] > 0) spans.push_back({ 0, downbeats[0], true, false });
    for (size_t i = 0; i + 1 < downbeats.size(); i++) spans.push_back({ downbeats[i], downbeats[i + 1], false, false });
    if (downbeats.back() < (int) beats.size() - 1) spans.push_back({ downbeats.back(), (int) beats.size() - 1, false, true });
    if (spans.empty()) { if (err) *err = "No positive-length measure exists between downbeats"; return false; }

    for (size_t mi = 0; mi < spans.size(); mi++) {
        const Span & sp = spans[mi];
        int          beat_count = sp.end - sp.start;
        std::string  prefix = "Measure " + std::to_string(mi);
        if (beat_count < 1) { if (err) *err = prefix + ": empty downbeat span"; return false; }
        std::vector<int> ids, dens, nums;
        for (int i = sp.start; i < sp.end; i++) {
            ids.push_back(beats[(size_t) i].beat_id);
            dens.push_back(beats[(size_t) i].denominator);
            nums.push_back(beats[(size_t) i].declared_numerator);
        }
        for (int i = 0; i < beat_count; i++) {
            if (ids[(size_t) i] != ids[0] + i) {
                // the beat tracker mislabels a bar now and then, one bad bar should not cost the whole score
                diag.push_back("measure " + std::to_string(mi) + " (beat rows " + std::to_string(sp.start + 1) + "-" + std::to_string(sp.end) + "): non-consecutive beat IDs " + list_text(ids) + ", counted as one bar of " + std::to_string(beat_count) + " beats");
                for (int k = 0; k < beat_count; k++) ids[(size_t) k] = ids[0] + k;
                break;
            }
        }
        if (!sp.pickup && ids[0] != 1) { if (err) *err = prefix + ": full measure does not start at beat ID 1"; return false; }
        int  denominator    = mode_first_tiebreak(dens);
        int  declared_num   = mode_first_tiebreak(nums);
        bool num_conflict   = std::any_of(nums.begin(), nums.end(), [&](int v) { return v != beat_count; });
        bool den_conflict   = std::any_of(dens.begin(), dens.end(), [&](int v) { return v != denominator; });
        bool same_nums      = std::set<int>(nums.begin(), nums.end()).size() == 1;
        bool pad_final      = sp.partial && same_nums && !den_conflict && declared_num >= beat_count;
        if (pad_final && declared_num > beat_count) {
            diag.push_back("measure " + std::to_string(mi) + ": padded final " + std::to_string(beat_count) + "/" + std::to_string(denominator) +
                           " span to declared " + std::to_string(declared_num) + "/" + std::to_string(denominator) + " with trailing rest");
        } else if (num_conflict) {
            diag.push_back("measure " + std::to_string(mi) + ": inferred " + std::to_string(beat_count) + "/" + std::to_string(denominator) +
                           " from downbeat span; declared numerators were " + list_text(nums));
        }
        if (den_conflict) {
            diag.push_back("measure " + std::to_string(mi) + ": placed denominator " + std::to_string(denominator) +
                           " at the measure boundary; row declarations were " + list_text(dens));
        }
        Measure m;
        m.index             = (int) mi;
        m.start_beat        = sp.start;
        m.end_beat          = sp.end;
        m.numerator         = beat_count;
        m.denominator       = denominator;
        m.pickup            = sp.pickup;
        m.partial           = sp.partial;
        m.inferred          = sp.pickup || sp.partial || num_conflict || den_conflict;
        m.notated_numerator = pad_final ? declared_num : beat_count;
        measures.push_back(m);
    }
    if (measures.size() >= 2) {
        Measure &       first = measures[0];
        const Measure & next  = measures[1];
        double first_dur = (double) first.numerator / first.denominator;
        double next_dur  = (double) next.abc_numerator() / next.abc_denominator();
        if (first_dur < next_dur) {
            diag.push_back("measure 0: padded leading " + std::to_string(first.numerator) + "/" + std::to_string(first.denominator) + " span to " +
                           std::to_string(next.abc_numerator()) + "/" + std::to_string(next.abc_denominator()) + " with preceding rest");
            first.inferred            = true;
            first.notated_numerator   = next.abc_numerator();
            first.notated_denominator = next.abc_denominator();
            first.pad_before          = true;
        }
    }
    return true;
}

bool build_grid(const std::vector<BeatEvent> & beats, const std::vector<Measure> & measures, AbcScore & s, std::string * err) {
    std::vector<int> interval_den(beats.size() - 1, 0);
    for (const Measure & m : measures) {
        for (int i = m.start_beat; i < m.end_beat; i++) interval_den[(size_t) i] = m.denominator;
    }
    if (std::any_of(interval_den.begin(), interval_den.end(), [](int d) { return d == 0; })) {
        if (err) *err = "Downbeat spans do not cover every beat interval";
        return false;
    }
    double quarter = 0.0;
    s.subbeat_quarters.push_back(0.0);
    for (size_t i = 0; i + 1 < beats.size(); i++) {
        double start = beats[i].time, end = beats[i + 1].time;
        int    den   = interval_den[i];
        for (int k = 0; k < SUBBEAT_DIVISION; k++) {
            s.subbeat_times.push_back(start + (end - start) * k / SUBBEAT_DIVISION);
            s.subbeat_denominators.push_back(den);
            quarter += 4.0 / den / SUBBEAT_DIVISION;
            s.subbeat_quarters.push_back(quarter);
        }
    }
    s.subbeat_times.push_back(beats.back().time);
    s.subbeat_denominators.push_back(interval_den.back());
    return true;
}

int quantize_time(double time, const std::vector<double> & times) {
    int n = (int) times.size() - 1, idx = 0;
    while (idx < n && (times[(size_t) idx] + times[(size_t) idx + 1]) / 2 < time) idx++;
    return idx;
}

int clamp_index(int t, size_t n) {
    return std::max(0, std::min(t, (int) n - 1));
}

bool fill_intervals(const std::vector<Interval> & rows, const std::vector<double> & times, const std::string & def,
                    std::vector<std::string> & out, std::string *) {
    out.assign(times.size(), def);
    for (const Interval & r : rows) {
        int a = clamp_index(quantize_time(r.start, times), out.size());
        int b = clamp_index(quantize_time(r.end, times), out.size());
        // a label flicker shorter than one subbeat rounds to nothing, skip it instead of failing the song
        if (b <= a) continue;
        std::fill(out.begin() + a, out.begin() + b, r.label);
    }
    if (out.size() > 1) out.back() = out[out.size() - 2];
    return true;
}

bool notes_to_arr(std::vector<MidiNote> notes, const std::vector<double> & times, const char * voice, std::vector<int> & out, std::string *) {
    out.assign(times.size(), 0);
    std::sort(notes.begin(), notes.end(), [](const MidiNote & a, const MidiNote & b) {
        if (a.start != b.start) return a.start < b.start;
        if (a.end != b.end) return a.end < b.end;
        return a.pitch < b.pitch;
    });
    int squeezed = 0, dropped = 0;
    for (const MidiNote & n : notes) {
        int       a    = clamp_index(quantize_time(n.start, times), out.size());
        int       b    = clamp_index(quantize_time(n.end, times), out.size());
        const int want = b - a;
        // a blip under one subbeat still gets one, a note that rounds onto the last one starts after it, the song never fails over either
        if (b <= a) b = std::min(a + 1, (int) out.size() - 1);
        while (a < b && out[(size_t) a] != 0) a++;
        for (int t = a; t < b; t++) {
            if (out[(size_t) t] != 0) {
                b = t;
                break;
            }
        }
        if (a >= b) {
            dropped++;
            continue;
        }
        if (want > 0 && b - a < want) squeezed++;
        int sustain = n.pitch * 2 + 2;
        std::fill(out.begin() + a, out.begin() + b, sustain);
        out[(size_t) a] = sustain + 1;
    }
    if (squeezed || dropped) fprintf(stderr, "[sheetsage] %s: %d notes shortened and %d dropped to fit the subbeat grid\n", voice, squeezed, dropped);
    return true;
}

}  // namespace

bool build_abc_score(const std::vector<MidiNote> & notes, const std::vector<BeatEvent> & beats, const std::vector<Interval> & chords,
                     const std::vector<Interval> & keys, const std::vector<Interval> & structures, bool melody_only, AbcScore & out,
                     std::string * err) {
    out = AbcScore{};
    if (!validate_beats(beats, err) || !validate_intervals(keys, "key", err) || !validate_intervals(structures, "structure", err)) {
        return false;
    }
    if (keys.empty()) { if (err) *err = "keys: at least one key interval is required"; return false; }
    std::vector<Interval> norm_keys = keys;
    for (Interval & k : norm_keys) {
        if (!key_symbol_to_abc(k.label, k.label, err)) return false;
    }
    if (!melody_only) {
        if (!validate_intervals(chords, "chord", err)) return false;
        for (const Interval & c : chords) {
            std::string tmp;
            if (!chord_symbol_to_abc(c.label, tmp, err)) return false;
        }
    }
    out.beats = beats;
    if (!infer_measures(beats, out.measures, out.diagnostics, err) || !build_grid(beats, out.measures, out, err)) {
        return false;
    }
    for (int track = 0; track < 2; track++) {
        std::vector<MidiNote> voice;
        for (const MidiNote & n : notes) {
            if (n.track == track) voice.push_back(n);
        }
        if (!notes_to_arr(voice, out.subbeat_times, track == 0 ? "Vocal" : "Ins", out.voice_arrs[track], err)) return false;
    }
    if (!fill_intervals(norm_keys, out.subbeat_times, norm_keys[0].label, out.key_arr, err)) return false;
    if (melody_only) {
        out.chord_arr.assign(out.subbeat_times.size(), "N");
    } else if (!fill_intervals(chords, out.subbeat_times, "N", out.chord_arr, err)) {
        return false;
    }
    for (const Interval & s : structures) {
        out.structure_events.emplace_back(clamp_index(quantize_time(s.start, out.subbeat_times), out.subbeat_times.size()), s.label);
    }
    return true;
}

double estimate_tempo(const AbcScore & score) {
    double seconds  = score.subbeat_times.back() - score.subbeat_times.front();
    double quarters = score.subbeat_quarters.back() - score.subbeat_quarters.front();
    if (seconds <= 0 || quarters <= 0) return 0.0;
    return quarters / seconds * 60.0;
}

std::vector<MeasureGroup> measure_groups(const AbcScore & score) {
    std::vector<MeasureGroup> groups;
    const Measure &           first = score.measures[0];
    std::pair<int, int>       active_meter{ first.abc_numerator(), first.abc_denominator() };
    std::string               active_key = score.key_arr[(size_t) first.start_t()];
    std::string               active_structure;
    for (const Measure & m : score.measures) {
        std::pair<int, int> meter{ m.abc_numerator(), m.abc_denominator() };
        std::string         key = score.key_arr[(size_t) m.start_t()];
        bool meter_changed = meter != active_meter, key_changed = key != active_key;
        std::vector<std::string> labels;
        for (const auto & ev : score.structure_events) {
            if (ev.first < m.start_t() || ev.first >= m.end_t()) continue;
            std::string clean;
            for (char c : ev.second) {
                if (isspace((unsigned char) c)) { if (!clean.empty() && clean.back() != ' ') clean += ' '; }
                else clean += c;
            }
            while (!clean.empty() && clean.back() == ' ') clean.pop_back();
            if (!clean.empty() && clean != active_structure) {
                labels.push_back(clean);
                active_structure = clean;
            }
        }
        if (groups.empty() || groups.back().measures.size() >= 4 || meter_changed || key_changed || !labels.empty()) {
            groups.push_back(MeasureGroup{ { m }, labels, meter_changed, key_changed });
        } else {
            groups.back().measures.push_back(m);
        }
        active_meter = meter;
        active_key   = score.key_arr[(size_t) m.end_t() - 1];
    }
    return groups;
}

}  // namespace yue2::sheetsage
