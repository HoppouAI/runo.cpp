#include "sheetsage/exports.h"

#include <algorithm>
#include <cmath>
#include <map>

namespace yue2::sheetsage {

namespace {

constexpr int RESOLUTION = 960;
constexpr int TEMPO_US   = 500000;  // 120 bpm, so 1920 ticks per second

int to_tick(double seconds) {
    return (int) std::llround(seconds * RESOLUTION * 1000000.0 / TEMPO_US);
}

void put_varlen(std::string & out, uint32_t value) {
    uint8_t buf[5];
    int     n    = 0;
    buf[n++]     = value & 0x7f;
    while ((value >>= 7) != 0) buf[n++] = 0x80 | (value & 0x7f);
    while (n--) out.push_back((char) buf[n]);
}

void put_be32(std::string & out, uint32_t v) {
    for (int s = 24; s >= 0; s -= 8) out.push_back((char) ((v >> s) & 0xff));
}

void put_be16(std::string & out, uint16_t v) {
    out.push_back((char) (v >> 8));
    out.push_back((char) (v & 0xff));
}

struct MidiEvent {
    int         tick;
    int         order;  // offs before ons at the same tick
    std::string bytes;
};

std::string track_chunk(std::vector<MidiEvent> events) {
    std::stable_sort(events.begin(), events.end(), [](const MidiEvent & a, const MidiEvent & b) {
        return a.tick != b.tick ? a.tick < b.tick : a.order < b.order;
    });
    std::string data;
    int         last = 0;
    for (const MidiEvent & e : events) {
        put_varlen(data, (uint32_t) (e.tick - last));
        data += e.bytes;
        last = e.tick;
    }
    put_varlen(data, 0);
    data += std::string("\xff\x2f\x00", 3);
    std::string chunk = "MTrk";
    put_be32(chunk, (uint32_t) data.size());
    return chunk + data;
}

std::string meta(uint8_t type, const std::string & payload) {
    std::string s = "\xff";
    s.push_back((char) type);
    put_varlen(s, (uint32_t) payload.size());
    return s + payload;
}

}  // namespace

std::string midi_bytes(const std::vector<MidiTrack> & tracks) {
    std::string out = "MThd";
    put_be32(out, 6);
    put_be16(out, 1);
    put_be16(out, (uint16_t) (tracks.size() + 1));
    put_be16(out, RESOLUTION);
    std::string tempo;
    tempo.push_back((char) (TEMPO_US >> 16));
    tempo.push_back((char) ((TEMPO_US >> 8) & 0xff));
    tempo.push_back((char) (TEMPO_US & 0xff));
    out += track_chunk({ { 0, 0, meta(0x51, tempo) } });
    int channel = 0;
    for (const MidiTrack & t : tracks) {
        if (channel == 9) channel++;  // skip the drum channel like pretty_midi
        std::vector<MidiEvent> events;
        events.push_back({ 0, 0, meta(0x03, t.name) });
        std::string program = std::string(1, (char) (0xc0 | channel));
        program.push_back((char) t.program);
        events.push_back({ 0, 1, program });
        for (const MidiNote & n : t.notes) {
            std::string on = std::string(1, (char) (0x90 | channel));
            on.push_back((char) n.pitch);
            on.push_back((char) t.velocity);
            std::string off = std::string(1, (char) (0x80 | channel));
            off.push_back((char) n.pitch);
            off.push_back((char) 64);
            events.push_back({ to_tick(n.start), 3, on });
            events.push_back({ to_tick(n.end), 2, off });
        }
        out += track_chunk(std::move(events));
        channel = (channel + 1) % 16;
    }
    return out;
}

namespace {

const std::map<std::string, std::vector<int>> QUALITY_BITMAPS = {
    { "maj", { 0, 4, 7 } },        { "min", { 0, 3, 7 } },        { "aug", { 0, 4, 8 } },         { "dim", { 0, 3, 6 } },
    { "sus4", { 0, 5, 7 } },       { "sus2", { 0, 2, 7 } },       { "7", { 0, 4, 7, 10 } },       { "maj7", { 0, 4, 7, 11 } },
    { "min7", { 0, 3, 7, 10 } },   { "minmaj7", { 0, 3, 7, 11 } }, { "maj6", { 0, 4, 7, 9 } },    { "min6", { 0, 3, 7, 9 } },
    { "dim7", { 0, 3, 6, 9 } },    { "hdim7", { 0, 3, 6, 10 } },  { "maj9", { 0, 2, 4, 7, 11 } }, { "min9", { 0, 2, 3, 7, 10 } },
    { "9", { 0, 2, 4, 7, 10 } },   { "b9", { 0, 1, 4, 7, 10 } },  { "#9", { 0, 3, 4, 7, 10 } },   { "min11", { 0, 2, 3, 5, 7, 10 } },
    { "11", { 0, 4, 5, 7, 10 } },  { "#11", { 0, 4, 6, 7, 10 } }, { "maj13", { 0, 2, 4, 5, 7, 9, 11 } },
    { "min13", { 0, 2, 3, 5, 7, 9, 10 } }, { "13", { 0, 2, 4, 5, 7, 9, 10 } }, { "b13", { 0, 2, 4, 5, 7, 8, 10 } },
    { "1", { 0 } },                { "5", { 0, 7 } },             { "", { 0, 4, 7 } },
};

int pitch_class(const std::string & root) {
    static const std::map<char, int> natural = { { 'C', 0 }, { 'D', 2 }, { 'E', 4 }, { 'F', 5 }, { 'G', 7 }, { 'A', 9 }, { 'B', 11 } };
    auto                             it      = root.empty() ? natural.end() : natural.find(root[0]);
    if (it == natural.end()) return -1;
    int pc = it->second;
    for (size_t i = 1; i < root.size(); i++) pc += root[i] == '#' ? 1 : root[i] == 'b' ? -1 : 0;
    return (pc % 12 + 12) % 12;
}

int degree_semitone(const std::string & text) {
    static const int scale[7] = { 0, 2, 4, 5, 7, 9, 11 };
    size_t           pos      = text.find_first_not_of("#b");
    if (pos == std::string::npos) return -1;
    int degree = std::atoi(text.c_str() + pos);
    if (degree < 1) return -1;
    int semi = scale[(degree - 1) % 7] + 12 * ((degree - 1) / 7);
    for (size_t i = 0; i < pos; i++) semi += text[i] == '#' ? 1 : -1;
    return semi;
}

}  // namespace

// mirrors mir_eval.chord.encode with reduce_extended_chords for the closed label set
std::vector<int> chord_pitches(const std::string & label) {
    if (label == "N" || label == "X" || label == "?") return {};
    std::string body = label, bass = "1";
    size_t      slash = body.find('/');
    if (slash != std::string::npos) {
        bass = body.substr(slash + 1);
        body = body.substr(0, slash);
    }
    std::vector<std::string> degrees;
    size_t                   paren = body.find('(');
    if (paren != std::string::npos) {
        std::string inner = body.substr(paren + 1);
        inner.erase(std::remove(inner.begin(), inner.end(), ')'), inner.end());
        body = body.substr(0, paren);
        for (size_t start = 0; start <= inner.size();) {
            size_t comma = inner.find(',', start);
            degrees.push_back(inner.substr(start, comma == std::string::npos ? std::string::npos : comma - start));
            if (comma == std::string::npos) break;
            start = comma + 1;
        }
    }
    std::string root = body, quality = degrees.empty() ? "maj" : "";
    size_t      colon = body.find(':');
    if (colon != std::string::npos) {
        root = body.substr(0, colon);
        if (colon + 1 < body.size()) quality = body.substr(colon + 1);
    }
    int root_pc = pitch_class(root);
    auto q      = QUALITY_BITMAPS.find(quality);
    if (root_pc < 0 || q == QUALITY_BITMAPS.end()) return {};
    int bitmap[12] = { 0 };
    for (int i : q->second) bitmap[i] = 1;
    bitmap[0] = 1;
    for (const std::string & d : degrees) {
        bool remove = !d.empty() && d[0] == '*';
        int  semi   = degree_semitone(remove ? d.substr(1) : d);
        if (semi >= 0) bitmap[semi % 12] += remove ? -1 : 1;
    }
    int bass_semi = degree_semitone(bass);
    if (bass_semi < 0) bass_semi = 0;
    std::vector<int> pitches = { 36 + (root_pc + bass_semi % 12) % 12 };
    for (int i = 0; i < 12; i++) {
        if (bitmap[i] > 0) pitches.push_back(48 + root_pc + i);
    }
    std::sort(pitches.begin(), pitches.end());
    pitches.erase(std::unique(pitches.begin(), pitches.end()), pitches.end());
    return pitches;
}

}  // namespace yue2::sheetsage
