#include "sheetsage/events.h"

#include <algorithm>
#include <cmath>

namespace yue2::sheetsage {

namespace {

constexpr double EPS = 1e-4;

int field_index(Field f) {
    return (int) f;
}

void fill(std::vector<uint8_t> & mask, int start, int end) {
    std::fill(mask.begin() + start, mask.begin() + end, 1);
}

}  // namespace

void GrammarState::allowed(std::vector<uint8_t> & mask) const {
    mask.assign((size_t) v_.n_tokens, 0);
    if (incomplete_ == Incomplete::ChordAfterBass) {
        fill(mask, v_.detail_start, v_.detail_start + v_.no_chord());
        return;
    }
    if (payload_count_ > 0) {
        mask[Vocab::EOS] = 1;
    }
    if ((payload_count_ > 0 || in_shift_) && shift_run_ < 4) {
        fill(mask, v_.shift_start, v_.time_start);
    }
    if (incomplete_ == Incomplete::RhythmAfterMeter) {
        fill(mask, v_.eighth_start, v_.structure_start);
        return;
    }
    if (incomplete_ == Incomplete::MelodyAfterPitch) {
        fill(mask, v_.duration_start, v_.n_tokens);
        fill(mask, v_.pitch_start, v_.duration_start);
        return;
    }
    if (last_field_index_ < field_index(Field::Timestamp)) fill(mask, v_.time_start, v_.meter_start);
    if (last_field_index_ < field_index(Field::Rhythm)) fill(mask, v_.meter_start, v_.structure_start);
    if (last_field_index_ < field_index(Field::Structure)) fill(mask, v_.structure_start, v_.key_start);
    if (last_field_index_ < field_index(Field::Key)) fill(mask, v_.key_start, v_.majmin_start);
    if (last_field_index_ < field_index(Field::Chord)) {
        if (v_.refined()) {
            fill(mask, v_.bass_start, v_.detail_start);
            mask[(size_t) (v_.detail_start + v_.no_chord())] = 1;
        } else {
            fill(mask, v_.full_start, v_.pitch_start);
        }
    }
    if (last_field_index_ <= field_index(Field::Melody)) fill(mask, v_.pitch_start, v_.duration_start);
}

bool GrammarState::update(int token) {
    TokenType type = v_.type(token);
    if (token == Vocab::EOS) {
        return true;
    }
    if (type == TokenType::SubbeatShift) {
        if (!in_shift_ && payload_count_ > 0) {
            payload_count_    = 0;
            last_field_index_ = -1;
            incomplete_       = Incomplete::None;
        }
        in_shift_ = true;
        shift_run_++;
        return false;
    }
    in_shift_  = false;
    shift_run_ = 0;
    payload_count_++;
    incomplete_ = Incomplete::None;
    switch (type) {
        case TokenType::Time:           last_field_index_ = field_index(Field::Timestamp); break;
        case TokenType::Meter:          last_field_index_ = field_index(Field::Rhythm); incomplete_ = Incomplete::RhythmAfterMeter; break;
        case TokenType::EighthPosition: last_field_index_ = field_index(Field::Rhythm); break;
        case TokenType::Structure:      last_field_index_ = field_index(Field::Structure); break;
        case TokenType::Key:            last_field_index_ = field_index(Field::Key); break;
        case TokenType::ChordBass:      last_field_index_ = field_index(Field::Chord); incomplete_ = Incomplete::ChordAfterBass; break;
        case TokenType::ChordDetail:
        case TokenType::ChordFull:
        case TokenType::ChordMajmin:    last_field_index_ = field_index(Field::Chord); break;
        case TokenType::Pitch:          last_field_index_ = field_index(Field::Melody); incomplete_ = Incomplete::MelodyAfterPitch; break;
        case TokenType::Duration:       last_field_index_ = field_index(Field::Melody); break;
        default: break;
    }
    return false;
}

void refresh_notes(const Vocab & vocab, Event & event) {
    event.notes.clear();
    auto it = event.tokens.find(Field::Melody);
    if (it == event.tokens.end()) {
        return;
    }
    const std::vector<int> & toks = it->second;
    for (size_t i = 0; i < toks.size();) {
        Note note;
        int  pitch_id  = toks[i] - vocab.pitch_start;
        note.pitch     = pitch_id % 128;
        note.track     = pitch_id >= 128 ? 1 : 0;
        if (i + 1 < toks.size() && vocab.type(toks[i + 1]) == TokenType::Duration) {
            note.duration_bin = toks[i + 1] - vocab.duration_start;
            i += 2;
        } else {
            i += 1;
        }
        note.duration_steps = vocab.duration_steps(note.duration_bin);
        event.notes.push_back(note);
    }
}

static bool strict_payload_ok(const Vocab & vocab, Field field, const std::vector<int> & toks, std::string * err) {
    std::vector<TokenType> types;
    for (int t : toks) {
        types.push_back(vocab.type(t));
    }
    switch (field) {
        case Field::Timestamp:
            if (types.size() != 1 || types[0] != TokenType::Time) {
                *err = "timestamp event must contain exactly one time token";
                return false;
            }
            break;
        case Field::Rhythm: {
            bool one = types.size() == 1 && types[0] == TokenType::EighthPosition;
            bool two = types.size() == 2 && types[0] == TokenType::Meter && types[1] == TokenType::EighthPosition;
            if (!one && !two) {
                *err = "invalid rhythm payload";
                return false;
            }
            break;
        }
        case Field::Chord:
            if (types.size() == 2 && types[0] == TokenType::ChordBass && types[1] == TokenType::ChordDetail) break;
            [[fallthrough]];
        case Field::Structure:
        case Field::Key:
            if (types.size() != 1) {
                *err = "field must contain exactly one token";
                return false;
            }
            break;
        case Field::Melody:
            for (size_t i = 0; i < types.size();) {
                if (types[i] != TokenType::Pitch) {
                    *err = "melody payload must contain pitch tokens with optional duration";
                    return false;
                }
                i += (i + 1 < types.size() && types[i + 1] == TokenType::Duration) ? 2 : 1;
            }
            break;
        default: break;
    }
    return true;
}

bool decode_sequence(const Vocab & vocab, const std::vector<int> & input, bool strict, Decoded & out, std::string * err) {
    out = Decoded{};
    std::vector<int> tokens = input;
    while (!tokens.empty() && tokens.back() == Vocab::PAD) {
        tokens.pop_back();
    }
    if (tokens.empty() || tokens[0] != Vocab::SOS) {
        *err = "sequence must begin with <|sos|>";
        return false;
    }
    auto out_it = std::find(tokens.begin() + 1, tokens.end(), Vocab::OUT);
    if (out_it == tokens.end()) {
        *err = "sequence is missing <|out|>";
        return false;
    }
    size_t out_index = (size_t) (out_it - tokens.begin());
    std::vector<uint8_t> active((size_t) Field::None, 0);
    int                  previous = -1;
    for (size_t i = 1; i < out_index; i++) {
        if (vocab.type(tokens[i]) != TokenType::Prompt) {
            *err = "token " + std::to_string(tokens[i]) + " is not a prompt token";
            return false;
        }
        const Field prompt_field = vocab.prompt_field(tokens[i]);
        const int   order        = (int) prompt_field * 256 + tokens[i] - vocab.prompt_start;
        if (strict && order <= previous) {
            *err = "prompt tokens are not in canonical schema order";
            return false;
        }
        previous = order;
        out.prompts.push_back(vocab.prompts[(size_t) (tokens[i] - vocab.prompt_start)]);
        active[(size_t) prompt_field] = 1;
    }

    size_t pos     = out_index + 1;
    int    current = 0;
    while (pos < tokens.size()) {
        if (tokens[pos] == Vocab::EOS) {
            out.has_eos = true;
            pos++;
            break;
        }
        if (vocab.type(tokens[pos]) != TokenType::SubbeatShift) {
            *err = "event at token index " + std::to_string(pos) + " has no subbeat shift";
            return false;
        }
        while (pos < tokens.size() && vocab.type(tokens[pos]) == TokenType::SubbeatShift) {
            current += tokens[pos] - vocab.shift_start;
            pos++;
        }
        Event event;
        event.subbeat = current;
        while (pos < tokens.size()) {
            int       t    = tokens[pos];
            TokenType type = vocab.type(t);
            if (type == TokenType::SubbeatShift || t == Vocab::EOS) {
                break;
            }
            Field field = vocab.field(type);
            if (field == Field::None) {
                *err = "token " + std::to_string(t) + " has no field in schema v1";
                return false;
            }
            if (strict && !active[(size_t) field]) {
                *err = "token " + std::to_string(t) + " belongs to inactive output field";
                return false;
            }
            event.tokens[field].push_back(t);
            pos++;
        }
        if (event.tokens.empty()) {
            if (strict) {
                *err = "empty event at subbeat " + std::to_string(current);
                return false;
            }
            continue;
        }
        if (strict) {
            for (const auto & kv : event.tokens) {
                if (!strict_payload_ok(vocab, kv.first, kv.second, err)) {
                    return false;
                }
            }
        }
        refresh_notes(vocab, event);
        out.events.push_back(std::move(event));
    }
    if (strict && !out.has_eos) {
        *err = "sequence is missing <|eos|>";
        return false;
    }
    if (strict && pos != tokens.size()) {
        *err = "non-padding tokens follow <|eos|>";
        return false;
    }
    return true;
}

bool decode_generated(const Vocab & vocab, const std::vector<int> & tokens, Decoded & out, std::string * warning, std::string * err) {
    std::string strict_err;
    if (decode_sequence(vocab, tokens, true, out, &strict_err)) {
        return true;
    }
    bool recoverable = strict_err.find("empty event at subbeat") != std::string::npos ||
                       strict_err.find("belongs to inactive output field") != std::string::npos;
    if (!recoverable) {
        *err = strict_err;
        return false;
    }
    *warning = strict_err;
    return decode_sequence(vocab, tokens, false, out, err);
}

std::vector<int> encode_decoded(const Vocab & vocab, const Decoded & decoded) {
    std::vector<int> out = vocab.prompt_prefix(decoded.prompts);
    int              previous = 0;
    for (const Event & e : decoded.events) {
        std::vector<int> shift = vocab.shift_tokens(std::max(0, e.subbeat - previous));
        out.insert(out.end(), shift.begin(), shift.end());
        previous = e.subbeat;
        for (const auto & kv : e.tokens) {
            out.insert(out.end(), kv.second.begin(), kv.second.end());
        }
    }
    if (decoded.has_eos) {
        out.push_back(Vocab::EOS);
    }
    return out;
}

std::function<double(double)> event_time_map(const Decoded & decoded, const Vocab & vocab, double target) {
    std::map<int, double> anchors;
    for (const Event & e : decoded.events) {
        auto it = e.tokens.find(Field::Timestamp);
        if (it != e.tokens.end() && !it->second.empty()) {
            anchors[e.subbeat] = vocab.token_seconds(it->second[0]);
        }
    }
    if (anchors.empty()) {
        return [target](double step) { return std::min(target, std::max(0.0, step * 0.125)); };
    }
    std::vector<double> steps, times;
    for (const auto & kv : anchors) {
        steps.push_back(kv.first);
        times.push_back(kv.second);
    }
    double step_seconds = 0.125;
    if (steps.size() >= 2) {
        std::vector<double> rates;
        for (size_t i = 1; i < steps.size(); i++) {
            rates.push_back((times[i] - times[i - 1]) / std::max(steps[i] - steps[i - 1], 1.0));
        }
        std::sort(rates.begin(), rates.end());
        size_t n   = rates.size();
        double med = n % 2 ? rates[n / 2] : 0.5 * (rates[n / 2 - 1] + rates[n / 2]);
        if (std::isfinite(med) && med > 0) {
            step_seconds = med;
        }
    }
    auto clip = [target](double v) { return std::min(target, std::max(0.0, v)); };
    return [=](double step) {
        if (step <= steps.front()) return clip(times.front() + (step - steps.front()) * step_seconds);
        if (step >= steps.back()) return clip(times.back() + (step - steps.back()) * step_seconds);
        size_t hi = (size_t) (std::upper_bound(steps.begin(), steps.end(), step) - steps.begin());
        size_t lo = hi - 1;
        double f  = (step - steps[lo]) / (steps[hi] - steps[lo]);
        return times[lo] + f * (times[hi] - times[lo]);
    };
}

std::vector<Event> stitch_window(const Decoded & decoded, const Vocab & vocab, const std::function<double(double)> & lookup,
                                 double window_start, double accept_start, double accept_end, double duration, int window_index,
                                 int base) {
    std::vector<Event> accepted;
    for (const Event & e : decoded.events) {
        double abs_time = window_start + lookup(e.subbeat);
        if (abs_time < accept_start - EPS || abs_time >= accept_end - EPS || abs_time >= duration - EPS) {
            continue;
        }
        Event out          = e;
        out.time           = std::min(duration, std::max(0.0, abs_time));
        out.window_index   = window_index;
        out.window_start   = window_start;
        out.source_subbeat = e.subbeat;
        out.global_subbeat = base + e.subbeat;
        refresh_notes(vocab, out);
        for (Note & n : out.notes) {
            double end = window_start + lookup(e.subbeat + n.duration_steps);
            n.end_time = std::min(duration, std::max(out.time + 0.04, end));
        }
        accepted.push_back(std::move(out));
    }
    return accepted;
}

PrefixResult build_overlap_prefix(const std::vector<Event> & stitched, const Vocab & vocab, const std::vector<std::string> & prompts,
                                  double window_start, double prefix_end, double origin) {
    PrefixResult         result;
    std::vector<const Event *> source;
    for (const Event & e : stitched) {
        if (e.time >= window_start - EPS && e.time < prefix_end - EPS) {
            source.push_back(&e);
        }
    }
    std::stable_sort(source.begin(), source.end(), [](const Event * a, const Event * b) {
        return a->global_subbeat != b->global_subbeat ? a->global_subbeat < b->global_subbeat : a->time < b->time;
    });
    size_t first = source.size();
    for (size_t i = 0; i < source.size(); i++) {
        if (source[i]->has(Field::Timestamp) || source[i]->has(Field::Rhythm)) {
            first = i;
            break;
        }
    }
    if (first == source.size()) {
        return result;
    }
    source.erase(source.begin(), source.begin() + (long) first);
    result.base_subbeat = source[0]->global_subbeat;

    // context active before the first prefix event, taken from the whole stitched history
    std::map<Field, std::vector<int>> context;
    std::vector<int>                  meter;
    for (const Event & e : stitched) {
        if (e.time > source[0]->time + 1e-6) {
            continue;
        }
        for (Field f : { Field::Structure, Field::Key, Field::Chord }) {
            auto it = e.tokens.find(f);
            if (it != e.tokens.end() && !it->second.empty()) {
                context[f] = it->second;
            }
        }
        auto it = e.tokens.find(Field::Rhythm);
        if (it != e.tokens.end()) {
            for (int t : it->second) {
                if (vocab.type(t) == TokenType::Meter) {
                    meter = { t };
                    break;
                }
            }
        }
    }

    Decoded prefix;
    prefix.prompts = prompts;
    prefix.has_eos = false;
    for (const Event * src : source) {
        Event e   = *src;
        e.subbeat = std::max(0, src->global_subbeat - result.base_subbeat);
        if (e.has(Field::Timestamp)) {
            e.tokens[Field::Timestamp] = { vocab.time_token(src->time - origin) };
        }
        prefix.events.push_back(std::move(e));
    }
    Event & head = prefix.events[0];
    for (Field f : { Field::Structure, Field::Key, Field::Chord }) {
        if (!head.has(f) && context.count(f)) {
            head.tokens[f] = context[f];
        }
    }
    if (head.has(Field::Rhythm) && !meter.empty()) {
        std::vector<int> & rhythm    = head.tokens[Field::Rhythm];
        bool               has_meter = false, has_eighth = false;
        for (int t : rhythm) {
            has_meter |= vocab.type(t) == TokenType::Meter;
            has_eighth |= vocab.type(t) == TokenType::EighthPosition;
        }
        if (has_eighth && !has_meter) {
            rhythm.insert(rhythm.begin(), meter.begin(), meter.end());
        }
    }
    result.found  = true;
    result.tokens = encode_decoded(vocab, prefix);
    return result;
}

}  // namespace yue2::sheetsage
