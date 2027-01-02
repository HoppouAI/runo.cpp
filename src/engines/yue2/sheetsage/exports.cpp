#include "sheetsage/exports.h"

#include "sheetsage/spelling.h"

#include "json/json.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>

#ifdef _WIN32
#    include <direct.h>
#    define make_dir(p) _mkdir(p)
#else
#    include <sys/stat.h>
#    define make_dir(p) mkdir(p, 0755)
#endif

using json = nlohmann::json;

namespace yue2::sheetsage {

namespace {

const char * FIELD_NAMES[] = { "timestamp", "rhythm", "structure", "key", "chord", "melody" };

json field_value(const Event & e, Field f, const Vocab & vocab) {
    const std::vector<int> & toks = e.tokens.at(f);
    switch (f) {
        case Field::Timestamp: return e.time >= 0 ? e.time : vocab.token_seconds(toks[0]);
        case Field::Rhythm: {
            json r = json::object();
            for (int t : toks) {
                if (vocab.type(t) == TokenType::Meter) {
                    auto m     = vocab.meters[(size_t) (t - vocab.meter_start)];
                    r["meter"] = json::array({ m.first, m.second });
                } else if (vocab.type(t) == TokenType::EighthPosition) {
                    r["eighth_position"] = t - vocab.eighth_start;
                }
            }
            return r;
        }
        case Field::Structure: return vocab.structure_labels[(size_t) (toks[0] - vocab.structure_start)];
        case Field::Key: return vocab.key_label(toks[0]);
        case Field::Chord: return vocab.chord_label(toks);
        case Field::Melody: {
            json notes = json::array();
            for (const Note & n : e.notes) {
                notes.push_back({ { "pitch", n.pitch }, { "track", n.track }, { "duration_bin", n.duration_bin },
                                  { "duration_steps", n.duration_steps }, { "end_time", n.end_time } });
            }
            return notes;
        }
        default: return nullptr;
    }
}

json event_json(const Event & e, const Vocab & vocab) {
    json tokens = json::object(), values = json::object();
    for (int f = 0; f < 6; f++) {
        auto it = e.tokens.find((Field) f);
        if (it == e.tokens.end() || it->second.empty()) continue;
        tokens[FIELD_NAMES[f]] = it->second;
        values[FIELD_NAMES[f]] = field_value(e, (Field) f, vocab);
    }
    return { { "subbeat", e.subbeat },           { "tokens_by_field", tokens },        { "values", values },
             { "time", e.time },                 { "window_index", e.window_index },   { "window_start", e.window_start },
             { "source_subbeat", e.source_subbeat }, { "global_subbeat", e.global_subbeat } };
}

std::string num(double v) {
    char buf[64];
    snprintf(buf, sizeof(buf), "%.6f", v);
    std::string s = buf;
    s.erase(s.find_last_not_of('0') + 1);
    if (s.back() == '.') s += "0";
    return s;
}

std::string rows_text(const std::vector<std::vector<std::string>> & rows) {
    std::string out;
    for (const auto & r : rows) {
        for (size_t i = 0; i < r.size(); i++) out += (i ? "\t" : "") + r[i];
        out += "\n";
    }
    return out;
}

std::vector<Interval> interval_rows(const std::vector<Event> & events, Field f, const Vocab & vocab, double duration) {
    std::vector<Interval> rows;
    for (const Event & e : events) {
        if (!e.has(f)) continue;
        Interval iv;
        iv.start = e.time;
        iv.label = field_value(e, f, vocab).get<std::string>();
        rows.push_back(iv);
    }
    for (size_t i = 0; i < rows.size(); i++) rows[i].end = i + 1 < rows.size() ? rows[i + 1].start : duration;
    rows.erase(std::remove_if(rows.begin(), rows.end(), [](const Interval & r) { return r.end <= r.start; }), rows.end());
    return rows;
}

std::vector<std::vector<std::string>> interval_text(const std::vector<Interval> & rows) {
    std::vector<std::vector<std::string>> out;
    for (const Interval & r : rows) out.push_back({ num(r.start), num(r.end), r.label });
    return out;
}

void rhythm_rows(const std::vector<Event> & events, const Vocab & vocab, std::vector<BeatEvent> & beats, std::vector<std::string> & diag) {
    std::pair<int, int> meter{ 0, 0 };
    for (const Event & e : events) {
        if (!e.has(Field::Rhythm)) continue;
        int eighth = -1;
        for (int t : e.tokens.at(Field::Rhythm)) {
            if (vocab.type(t) == TokenType::Meter) meter = vocab.meters[(size_t) (t - vocab.meter_start)];
            else if (vocab.type(t) == TokenType::EighthPosition) eighth = t - vocab.eighth_start;
        }
        if (eighth < 0 || meter.first == 0) continue;
        int scaled = eighth * meter.second, position = scaled / 8;
        if (scaled % 8 || position >= meter.first) {
            // the model sometimes labels a beat past the bar, keep counting from the last beat instead
            const BeatEvent * prev = beats.empty() ? nullptr : &beats.back();
            position = prev && prev->declared_numerator == meter.first ? prev->beat_id % meter.first : 0;
            char buf[160];
            snprintf(buf, sizeof(buf), "beat at %.3f had eighth position %d in %d/%d, counted as beat %d", e.time, eighth, meter.first, meter.second, position + 1);
            diag.push_back(buf);
        }
        beats.push_back(BeatEvent{ e.time, position + 1, meter.first, meter.second });
    }
}

std::vector<MidiTrack> melody_tracks(const std::vector<MidiNote> & notes, int only_track = -1) {
    std::vector<MidiTrack> tracks;
    for (int t = 0; t < 2; t++) {
        MidiTrack track;
        track.name = t == 0 ? "Vocal" : "Ins";
        for (const MidiNote & n : notes) {
            if (n.track == t && n.end > n.start && (only_track < 0 || only_track == t)) track.notes.push_back(n);
        }
        tracks.push_back(track);
    }
    return tracks;
}

std::vector<MidiNote> notation_notes(const std::vector<MidiNote> & notes, std::vector<std::string> & diag) {
    std::vector<MidiNote> result;
    for (int track = 0; track < 2; track++) {
        std::vector<MidiNote> ordered;
        for (const MidiNote & n : notes) if (n.track == track) ordered.push_back(n);
        std::sort(ordered.begin(), ordered.end(), [](const MidiNote & a, const MidiNote & b) {
            if (a.start != b.start) return a.start < b.start;
            if (a.pitch != b.pitch) return a.pitch < b.pitch;
            return a.end < b.end;
        });
        for (size_t i = 0; i < ordered.size(); i++) {
            MidiNote n = ordered[i];
            if (i + 1 < ordered.size() && n.end > ordered[i + 1].start + 1e-6) {
                n.end = ordered[i + 1].start;
                char buf[128];
                snprintf(buf, sizeof(buf), "notation only: clipped track %d note at %.3f to next onset", track, n.start);
                diag.push_back(buf);
            }
            if (n.end > n.start + 1e-6) result.push_back(n);
        }
    }
    std::sort(result.begin(), result.end(), [](const MidiNote & a, const MidiNote & b) {
        return std::tie(a.start, a.end, a.pitch, a.track) < std::tie(b.start, b.end, b.pitch, b.track);
    });
    return result;
}

json playback(ExportResult & out, const std::vector<MidiNote> & notes, const std::vector<Interval> & chords, const AbcScore * score, double duration) {
    std::vector<MidiTrack> tracks = melody_tracks(notes);
    MidiTrack              chord_track;
    chord_track.name     = "Chords";
    chord_track.velocity = 48;
    json warnings        = json::array();
    std::vector<double> downbeats;
    if (score) {
        for (const BeatEvent & b : score->beats) if (b.beat_id == 1) downbeats.push_back(b.time);
    }
    for (const Interval & c : chords) {
        double           start = std::max(0.0, c.start), end = std::min(duration, c.end);
        std::vector<int> pitches = chord_pitches(c.label);
        std::vector<double> cuts = { start };
        for (double d : downbeats) if (start < d && d < end) cuts.push_back(d);
        cuts.push_back(end);
        for (size_t i = 0; i + 1 < cuts.size(); i++) {
            if (cuts[i + 1] <= cuts[i]) continue;
            for (int p : pitches) chord_track.notes.push_back(MidiNote{ cuts[i], cuts[i + 1], p, 2 });
        }
    }
    tracks.push_back(chord_track);
    out.midis["transcription"] = midi_bytes(tracks);
    out.midis["chords"]        = midi_bytes({ chord_track });
    json jtracks               = json::array();
    for (const MidiTrack & t : tracks) {
        json jn = json::array();
        for (const MidiNote & n : t.notes) {
            double tick = 1920.0;
            jn.push_back({ { "pitch", n.pitch }, { "start", std::llround(n.start * tick) / tick }, { "end", std::llround(n.end * tick) / tick }, { "velocity", t.velocity } });
        }
        jtracks.push_back({ { "name", t.name }, { "program", t.program }, { "notes", jn } });
    }
    json measures = json::array();
    if (score) {
        double position = 0.0;
        for (const Measure & m : score->measures) {
            double length = (double) m.abc_numerator() / m.abc_denominator(), actual = (double) m.numerator / m.denominator;
            measures.push_back({ { "index", m.index }, { "start", score->beats[(size_t) m.start_beat].time },
                                 { "end", std::min(score->beats[(size_t) m.end_beat].time, duration) }, { "score_start", position },
                                 { "score_end", position + length }, { "leading_rest", m.pad_before ? length - actual : 0.0 },
                                 { "trailing_rest", m.pad_before ? 0.0 : length - actual } });
            position += length;
        }
    }
    return { { "version", 1 }, { "duration", duration }, { "midi", "transcription.mid" }, { "tracks", jtracks }, { "measures", measures }, { "warnings", warnings } };
}

std::vector<BeatEvent> known_beats(const KnownGrid & grid, const std::vector<BeatEvent> & heard, double end) {
    const double        period = 60.0 / grid.bpm;
    std::vector<double> off;
    for (const BeatEvent & b : heard) off.push_back(b.time - std::round(b.time / period) * period);
    std::sort(off.begin(), off.end());
    // mp3s start a few ms late, anything bigger is a beat heard in the wrong place
    double late = off.empty() ? 0.0 : off[off.size() / 2];
    if (std::abs(late) > std::min(0.08, period / 8)) late = 0.0;
    const int bars = std::max(1, (int) std::ceil((end - 0.02) / (period * grid.beats)));
    std::vector<BeatEvent> beats;
    for (int i = 0; i <= bars * grid.beats; i++) beats.push_back(BeatEvent{ std::max(0.0, late) + i * period, i % grid.beats + 1, grid.beats, 4 });
    return beats;
}

// sections start on a bar, the decoder can place one a hair before it
std::vector<Interval> on_bars(std::vector<Interval> rows, const std::vector<BeatEvent> & beats) {
    auto nearest = [&](double t) {
        double best = beats.front().time;
        for (const BeatEvent & b : beats) if (b.beat_id == 1 && std::abs(b.time - t) < std::abs(best - t)) best = b.time;
        return best;
    };
    for (Interval & r : rows) {
        r.start = nearest(r.start);
        r.end   = nearest(r.end);
    }
    rows.erase(std::remove_if(rows.begin(), rows.end(), [](const Interval & r) { return r.end <= r.start; }), rows.end());
    return rows;
}

}  // namespace

std::string event_field_text(const Event & e, const Vocab & vocab) {
    std::string parts;
    for (int f = 0; f < 6; f++) {
        auto it = e.tokens.find((Field) f);
        if (it == e.tokens.end() || it->second.empty()) continue;
        std::string text = FIELD_NAMES[f];
        if ((Field) f == Field::Melody) {
            text += "=[";
            for (size_t i = 0; i < e.notes.size(); i++) {
                const Note & n = e.notes[i];
                text += (i ? "," : "") + std::string("pitch=") + std::to_string(n.pitch) + ":track=" + std::to_string(n.track) +
                        ":dur_bin=" + std::to_string(n.duration_bin) + ":dur_steps=" + std::to_string(n.duration_steps);
            }
            text += "]";
        } else if ((Field) f == Field::Rhythm) {
            json r = field_value(e, Field::Rhythm, vocab);
            text += "=";
            bool first = true;
            for (auto & kv : r.items()) {
                text += (first ? "" : ",") + kv.key() + ":" + (kv.value().is_array() ? "[" + std::to_string(kv.value()[0].get<int>()) + ", " + std::to_string(kv.value()[1].get<int>()) + "]" : kv.value().dump());
                first = false;
            }
        } else {
            json v = field_value(e, (Field) f, vocab);
            text += "=" + (v.is_string() ? v.get<std::string>() : num(v.get<double>()));
        }
        parts += (parts.empty() ? "" : "; ") + text;
    }
    return parts;
}

ExportResult export_transcription(const Transcription & result, const Vocab & vocab, bool melody_only, const KnownGrid & grid) {
    ExportResult out;
    const double duration = result.duration_seconds;
    std::vector<MidiNote> notes;
    // refined writes the vocal at sung pitch, stock sheetsage2 (and what flash and yue2 expect) an octave up
    const int vocal_shift = vocab.refined() ? 12 : 0;
    for (const Event & e : result.events) {
        for (const Note & n : e.notes) {
            double end = std::min(duration, n.end_time);
            int    pitch = n.track == 0 ? std::min(127, n.pitch + vocal_shift) : n.pitch;
            if (end > e.time) notes.push_back(MidiNote{ e.time, end, pitch, n.track });
        }
    }
    std::sort(notes.begin(), notes.end(), [](const MidiNote & a, const MidiNote & b) {
        return std::tie(a.start, a.end, a.pitch, a.track) < std::tie(b.start, b.end, b.pitch, b.track);
    });
    out.melody_notes = (int) notes.size();
    for (const MidiNote & n : notes) (n.track == 0 ? out.vocal_notes : out.instrumental_notes)++;

    json events = json::array();
    std::vector<std::vector<std::string>> events_tsv = { { "time", "global_subbeat", "fields" } };
    for (const Event & e : result.events) {
        events.push_back(event_json(e, vocab));
        events_tsv.push_back({ num(e.time), std::to_string(e.global_subbeat), event_field_text(e, vocab) });
    }
    json windows = json::array();
    for (const WindowRecord & w : result.windows) {
        windows.push_back({ { "start", w.plan.start }, { "end", w.plan.end }, { "accept_start", w.plan.accept_start }, { "accept_end", w.plan.accept_end },
                            { "prefix_end", w.plan.prefix_end }, { "generation_stop", w.plan.generation_stop }, { "prefix_tokens", w.prefix_tokens },
                            { "tokens", w.tokens }, { "events", w.events }, { "accepted_events", w.accepted_events }, { "seconds", w.elapsed_seconds } });
    }
    out.events_json = json({ { "prompts", result.prompts }, { "events", events }, { "has_eos", true }, { "windows", windows }, { "warnings", result.warnings } }).dump(2);
    out.labs["events"] = rows_text(events_tsv);
    out.midis["melody"] = midi_bytes(melody_tracks(notes));
    std::vector<std::vector<std::string>> full, vocal, ins;
    for (const MidiNote & n : notes) {
        full.push_back({ num(n.start), num(n.end), std::to_string(n.pitch), std::to_string(n.track) });
        (n.track == 0 ? vocal : ins).push_back({ num(n.start), num(n.end), std::to_string(n.pitch) });
    }
    out.labs["melody_full"]         = rows_text(full);
    out.labs["melody_vocal"]        = rows_text(vocal);
    out.labs["melody_instrumental"] = rows_text(ins);
    out.midis["melody_vocal"]        = midi_bytes(melody_tracks(notes, 0));
    out.midis["melody_instrumental"] = midi_bytes(melody_tracks(notes, 1));
    std::vector<Interval> keys   = interval_rows(result.events, Field::Key, vocab, duration);
    if (!grid.key.empty()) keys = { Interval{ 0.0, duration, grid.key } };
    std::vector<Interval> chords = correct_chord_rows(interval_rows(result.events, Field::Chord, vocab, duration), keys);
    std::vector<Interval> structs = interval_rows(result.events, Field::Structure, vocab, duration);
    out.labs["chord"]     = rows_text(interval_text(chords));
    out.labs["key"]       = rows_text(interval_text(keys));
    out.labs["structure"] = rows_text(interval_text(structs));
    std::vector<std::vector<std::string>> rhythm;
    for (const Event & e : result.events) {
        if (e.has(Field::Rhythm) || e.has(Field::Timestamp)) {
            rhythm.push_back({ num(e.time), e.has(Field::Rhythm) ? field_value(e, Field::Rhythm, vocab).dump() : "{}" });
        }
    }
    out.labs["rhythm_events"] = rows_text(rhythm);

    AbcScore    score;
    bool        have_score = false;
    std::string err;
    do {
        std::vector<BeatEvent> beats;
        rhythm_rows(result.events, vocab, beats, out.diagnostics);
        std::vector<std::vector<std::string>> beat_rows, downbeat_rows;
        for (const BeatEvent & b : beats) {
            beat_rows.push_back({ num(b.time), std::to_string(b.beat_id), std::to_string(b.declared_numerator), std::to_string(b.denominator) });
            if (b.beat_id == 1) downbeat_rows.push_back({ num(b.time) });
        }
        out.labs["beat"]     = rows_text(beat_rows);
        out.labs["downbeat"] = rows_text(downbeat_rows);
        if (grid.bpm > 0) beats = known_beats(grid, beats, grid.seconds > 0 ? std::min(grid.seconds, duration) : duration);
        if (beats.size() < 2) { err = "At least two decoded beats are required for ABC"; break; }
        std::vector<double> diffs;
        for (size_t i = beats.size() > 9 ? beats.size() - 9 : 0; i + 1 < beats.size(); i++) diffs.push_back(beats[i + 1].time - beats[i].time);
        std::sort(diffs.begin(), diffs.end());
        double period = diffs.size() % 2 ? diffs[diffs.size() / 2] : (diffs[diffs.size() / 2 - 1] + diffs[diffs.size() / 2]) / 2;
        if (period <= 0) { err = "Decoded beats must increase in time"; break; }
        double end = duration;
        for (const MidiNote & n : notes) end = std::max(end, n.end);
        std::vector<BeatEvent> abc_beats = beats;
        while (grid.bpm <= 0 && abc_beats.back().time < end - 1e-6) {
            BeatEvent prev = abc_beats.back();
            abc_beats.push_back(BeatEvent{ prev.time + period, prev.beat_id % prev.declared_numerator + 1, prev.declared_numerator, prev.denominator });
        }
        auto clip = [&](std::vector<Interval> rows) {
            std::vector<Interval> out_rows;
            for (Interval r : rows) {
                if (r.end > abc_beats.front().time && r.start < abc_beats.back().time) {
                    r.start = std::max(abc_beats.front().time, r.start);
                    r.end   = std::min(abc_beats.back().time, r.end);
                    out_rows.push_back(r);
                }
            }
            return out_rows;
        };
        if (keys.empty()) { err = "No key was decoded; cannot construct a keyed ABC score"; break; }
        std::vector<MidiNote> clean = notation_notes(notes, out.diagnostics);
        const std::vector<Interval> parts = grid.bpm > 0 ? on_bars(clip(structs), abc_beats) : clip(structs);
        if (!build_abc_score(clean, abc_beats, clip(chords), clip(keys), parts, melody_only, score, &err)) break;
        if (!score_to_abc(score, out.abc, &err)) break;
        out.diagnostics.insert(out.diagnostics.end(), score.diagnostics.begin(), score.diagnostics.end());
        out.abc_measures = (int) score.measures.size();
        have_score       = true;
    } while (false);
    if (!have_score) {
        out.abc.clear();
        out.abc_error = err;
    }
    json pb = playback(out, notes, melody_only ? std::vector<Interval>{} : chords, have_score ? &score : nullptr, duration);
    out.playback_json = pb.dump(2);
    return out;
}

bool write_export(const ExportResult & exported, const std::string & dir, std::string * err) {
    make_dir(dir.c_str());
    auto write = [&](const std::string & name, const std::string & data) {
        std::ofstream f(dir + "/" + name, std::ios::binary);
        if (!f) { if (err) *err = "cannot write " + dir + "/" + name; return false; }
        f << data;
        return true;
    };
    if (!exported.abc.empty() && !write("score.abc", exported.abc)) return false;
    if (!write("events.json", exported.events_json) || !write("playback.json", exported.playback_json)) return false;
    for (auto & kv : exported.labs) if (!write(kv.first + (kv.first == "events" ? ".tsv" : ".lab"), kv.second)) return false;
    for (auto & kv : exported.midis) if (!write(kv.first + ".mid", kv.second)) return false;
    return true;
}

}  // namespace yue2::sheetsage
