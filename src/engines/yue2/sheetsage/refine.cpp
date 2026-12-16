#include "sheetsage/refine.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <thread>

namespace yue2::sheetsage {

namespace {

constexpr int CHUNK_LIMIT = 1500 + 2 * 375;
constexpr int BAR_BEATS = 16, BEATS_LEFT = 16, BAR_GROUPS = 8;
constexpr int BINARY_KEY_BOUNDARY = 1, BINARY_BEAT = 2, BINARY_DOWNBEAT = 3, BINARY_GROUP = 4;

using States = std::map<std::pair<int, bool>, std::vector<float>>;

// softmax of logits[.., offset : offset + size] per frame
std::vector<float> slice_softmax(const std::vector<float> & logits, int frames, int total, int offset, int size) {
    std::vector<float> out((size_t) frames * size);
    for (int t = 0; t < frames; t++) {
        std::copy_n(logits.begin() + (std::ptrdiff_t) t * total + offset, size, out.begin() + (std::ptrdiff_t) t * size);
    }
    softmax_rows(out, size);
    return out;
}

std::vector<float> column_sigmoid(const std::vector<float> & logits, int frames, int total, int column) {
    std::vector<float> out((size_t) frames);
    for (int t = 0; t < frames; t++) out[(size_t) t] = logits[(size_t) t * total + column];
    sigmoid_all(out);
    return out;
}

struct Reader {
    const Model &  model;
    const States & states;
    int            frames;

    std::vector<float> logits(int head, const char * output, bool chunked) const {
        return model.heads[(size_t) head].logits(output, states.at({ head, chunked && frames > CHUNK_LIMIT }), frames);
    }

    // mean class probabilities of the heads, renormalized the way the reference's head mean is
    std::vector<float> classes(const std::vector<int> & heads, const char * output, int offset, int size) const {
        std::vector<float> mean;
        for (int h : heads) {
            const int          total = model.heads[(size_t) h].out.at(output).size;
            std::vector<float> p     = slice_softmax(logits(h, output, false), frames, total, offset, size);
            if (mean.empty()) mean.assign(p.size(), 0.0f);
            for (size_t i = 0; i < p.size(); i++) mean[i] += p[i] / (float) heads.size();
        }
        if (heads.size() > 1) {
            for (size_t at = 0; at < mean.size(); at += (size_t) size) {
                double sum = 0.0;
                for (int i = 0; i < size; i++) sum += mean[at + i] = std::max(mean[at + i], 1e-9f);
                for (int i = 0; i < size; i++) mean[at + i] = (float) (mean[at + i] / sum);
            }
        }
        return mean;
    }

    std::vector<float> chance(const std::vector<int> & heads, int column) const {
        std::vector<float> mean((size_t) frames, 0.0f);
        for (int h : heads) {
            const std::vector<float> p = column_sigmoid(logits(h, "binary", false), frames, model.heads[(size_t) h].out.at("binary").size, column);
            for (int t = 0; t < frames; t++) mean[(size_t) t] += p[(size_t) t] / (float) heads.size();
        }
        if (heads.size() > 1) {
            for (float & p : mean) p = std::min(std::max(p, 1e-6f), 1.0f - 1e-6f);
        }
        return mean;
    }
};

// log of the probabilities averaged over the next span frames, the last frame repeated past the end
std::vector<float> ahead(const std::vector<float> & probs, int frames, int size, int keep, int span, bool log_it = true) {
    std::vector<float>  out((size_t) frames * keep);
    std::vector<double> sum((size_t) keep, 0.0);
    auto row = [&](int t) { return probs.data() + (size_t) std::min(t, frames - 1) * size; };
    for (int t = 0; t < span; t++) {
        for (int i = 0; i < keep; i++) sum[(size_t) i] += row(t)[i];
    }
    for (int t = 0; t < frames; t++) {
        for (int i = 0; i < keep; i++) {
            const float mean = (float) (sum[(size_t) i] / span);
            out[(size_t) t * keep + i] = log_it ? std::log(std::max(mean, 1e-6f)) : mean;
            sum[(size_t) i] += row(t + span)[i] - row(t)[i];
        }
    }
    return out;
}

// logit of the largest probability within reach frames either side
std::vector<float> peak_logit(const std::vector<float> & probs, int reach) {
    const int          frames = (int) probs.size();
    std::vector<float> out((size_t) frames);
    for (int t = 0; t < frames; t++) {
        float peak = 0.0f;
        for (int u = std::max(0, t - reach); u <= std::min(frames - 1, t + reach); u++) peak = std::max(peak, probs[(size_t) u]);
        peak           = std::min(std::max(peak, 0.02f), 0.98f);
        out[(size_t) t] = std::log(peak) - std::log(1.0f - peak);
    }
    return out;
}

}  // namespace

void refine_window(const Model & model, const std::vector<std::vector<float>> & features, int frames, std::vector<float> & memory,
                   int n_memory, FrameTables & tables) {
    tables        = FrameTables{};
    tables.frames = frames;
    States states;
    for (const RescoreTerm & term : model.rescore) {
        for (int h : term.heads) states[{ h, false }];
    }
    for (int h : model.bar_heads) states[{ h, frames > CHUNK_LIMIT }];
    std::vector<std::thread> jobs;
    for (auto & entry : states) {
        jobs.emplace_back([&model, &features, &entry, frames] {
            entry.second = features[(size_t) entry.first.first];
            model.heads[(size_t) entry.first.first].states(entry.second, frames, entry.first.second);
        });
    }
    for (std::thread & job : jobs) job.join();
    const Reader read{ model, states, frames };

    // bar facts of the bar heads, averaged, projected onto the memory
    const int          width = model.hparams().dec_embd;
    std::vector<float> facts((size_t) frames * BAR_FEATURES, 0.0f);
    for (int h : model.bar_heads) {
        const std::vector<float> bar    = read.logits(h, "bar", true);
        const std::vector<float> binary = read.logits(h, "binary", true);
        const int                n_bin  = model.heads[(size_t) h].out.at("binary").size;
        const std::vector<float> parts[3] = { slice_softmax(bar, frames, BAR_BEATS + BEATS_LEFT + BAR_GROUPS, 0, BAR_BEATS),
                                              slice_softmax(bar, frames, BAR_BEATS + BEATS_LEFT + BAR_GROUPS, BAR_BEATS, BEATS_LEFT),
                                              slice_softmax(bar, frames, BAR_BEATS + BEATS_LEFT + BAR_GROUPS, BAR_BEATS + BEATS_LEFT, BAR_GROUPS) };
        const int                sizes[3]  = { BAR_BEATS, BEATS_LEFT, BAR_GROUPS };
        const std::vector<float> flags[3]  = { column_sigmoid(binary, frames, n_bin, BINARY_BEAT), column_sigmoid(binary, frames, n_bin, BINARY_DOWNBEAT),
                                               column_sigmoid(binary, frames, n_bin, BINARY_GROUP) };
        for (int t = 0; t < frames; t++) {
            float * row = facts.data() + (size_t) t * BAR_FEATURES;
            int     at  = 0;
            for (int p = 0; p < 3; p++) {
                for (int i = 0; i < sizes[p]; i++) row[at++] += parts[p][(size_t) t * sizes[p] + i] / (float) model.bar_heads.size();
            }
            for (int f = 0; f < 3; f++) row[at++] += flags[f][(size_t) t] / (float) model.bar_heads.size();
        }
    }
    if (!model.bar_heads.empty()) {
        parallel_for(std::min(frames, n_memory), [&](int t) {
            float * row = memory.data() + (size_t) t * width;
            for (int o = 0; o < width; o++) row[o] += model.bar_b[(size_t) o];
            for (int i = 0; i < BAR_FEATURES; i++) {
                const float   f = facts[(size_t) t * BAR_FEATURES + i];
                const float * w = model.bar_w.data() + (size_t) i * width;
                for (int o = 0; o < width; o++) row[o] += f * w[o];
            }
        });
    }

    for (const RescoreTerm & term : model.rescore) {
        if (term.term == "root") tables.root = ahead(read.classes(term.heads, "root", 0, 13), frames, 13, 12, 12);
        if (term.term == "bass") tables.bass = ahead(read.classes(term.heads, "bass", 0, 13), frames, 13, 12, 12);
        if (term.term == "key") tables.key = ahead(read.classes(term.heads, "key", 0, 24), frames, 24, 24, 50);
        if (term.term == "meter") tables.meter = ahead(read.classes(term.heads, "bar", 0, BAR_BEATS), frames, BAR_BEATS, BAR_BEATS, 8);
        if (term.term == "key_boundary") tables.key_boundary = peak_logit(read.chance(term.heads, BINARY_KEY_BOUNDARY), 25);
        if (term.term == "downbeat") tables.downbeat = peak_logit(read.chance(term.heads, BINARY_DOWNBEAT), 2);
        if (term.term == "quality") {
            // the quality given the root: log P(root, quality) minus log P(root)
            const int          n    = model.vocab().no_chord();
            std::vector<float> mean = ahead(read.classes(term.heads, "detail", 0, n + 1), frames, n + 1, n, 12, false);
            for (int t = 0; t < frames; t++) {
                float * row      = mean.data() + (size_t) t * n;
                float   roots[12] = {};
                for (int i = 0; i < n; i++) roots[i % 12] += row[i];
                for (int i = 0; i < n; i++) row[i] = std::log(std::max(row[i], 1e-6f)) - std::log(std::max(roots[i % 12], 1e-6f));
            }
            tables.quality = std::move(mean);
        }
    }
}

Rescorer::Rescorer(const Model & model, const FrameTables & tables, const std::vector<int> & prefix)
    : model_(model), v_(model.vocab()), t_(tables) {
    const int limit = model.hparams().window_frames() - 1;
    for (int token : prefix) {
        const TokenType type = v_.type(token);
        // same double rounding as the reference, it truncates seconds * hz
        if (type == TokenType::Time) now_ = std::min((int) (v_.token_seconds(token) * v_.time_hz) * FRAME_RATE / v_.time_hz, limit);
        if (type == TokenType::Key) key_seen_ = true;
        if (type == TokenType::Meter) active_meter_ = token - v_.meter_start;
    }
}

float Rescorer::weight(const char * term) const {
    for (const RescoreTerm & r : model_.rescore) {
        if (r.term == term) return r.weight;
    }
    return 0.0f;
}

void Rescorer::apply(std::vector<float> & logits, std::vector<uint8_t> & allowed, const GrammarState & state) const {
    if (state.incomplete() == GrammarState::Incomplete::RhythmAfterMeter && meter_changed_ && !t_.meter.empty()) {
        std::fill(allowed.begin() + v_.eighth_start + 1, allowed.begin() + v_.structure_start, (uint8_t) 0);
    }
    if (now_ >= t_.frames) return;
    const size_t now = (size_t) now_;
    const int    n   = v_.no_chord();
    if (!t_.root.empty()) {
        const float w = weight("root");
        for (int i = 0; i < n; i++) logits[(size_t) (v_.detail_start + i)] += w * t_.root[now * 12 + (size_t) (i % 12)];
    }
    if (!t_.quality.empty()) {
        const float w = weight("quality");
        for (int i = 0; i < n; i++) logits[(size_t) (v_.detail_start + i)] += w * t_.quality[now * (size_t) n + (size_t) i];
    }
    if (!t_.bass.empty()) {
        const float w = weight("bass");
        for (int i = 0; i < 12; i++) logits[(size_t) (v_.bass_start + i)] += w * t_.bass[now * 12 + (size_t) i];
    }
    if (!t_.key.empty()) {
        const float w = weight("key");
        for (int i = 0; i < Vocab::N_KEY; i++) logits[(size_t) (v_.key_start + i)] += w * t_.key[now * Vocab::N_KEY + (size_t) i];
    }
    if (!t_.key_boundary.empty() && key_seen_) {
        const float add = weight("key_boundary") * t_.key_boundary[now];
        for (int i = 0; i < Vocab::N_KEY; i++) logits[(size_t) (v_.key_start + i)] += add;
    }
    const float downbeat = t_.downbeat.empty() ? 0.0f : weight("downbeat") * t_.downbeat[now];
    logits[(size_t) v_.eighth_start] += downbeat;
    if (t_.meter.empty() || active_meter_ < 0) return;
    // a new meter with the same beat unit follows the bar length the heads hear, and starts a bar
    const float   w     = weight("meter");
    auto          beats = [&](int m) { return (size_t) (std::min(v_.meters[(size_t) m].first, 16) - 1); };
    const float * table = t_.meter.data() + now * 16;
    for (int m = 0; m < (int) v_.meters.size(); m++) {
        if (m == active_meter_) continue;
        float & logit = logits[(size_t) (v_.meter_start + m)];
        if (v_.meters[(size_t) m].second == v_.meters[(size_t) active_meter_].second) logit += w * (table[beats(m)] - table[beats(active_meter_)]);
        logit += downbeat;
    }
}

void Rescorer::update(int token) {
    const TokenType type = v_.type(token);
    if (type == TokenType::Time) {
        now_ = std::min(std::max((int) (v_.token_seconds(token) * FRAME_RATE), 0), model_.hparams().window_frames() - 1);
    } else if (type == TokenType::Key) {
        key_seen_ = true;
    } else if (type == TokenType::Meter) {
        const int meter = token - v_.meter_start;
        meter_changed_  = active_meter_ >= 0 && meter != active_meter_;
        active_meter_   = meter;
    }
}

}  // namespace yue2::sheetsage
