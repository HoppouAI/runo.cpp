#include "yue2/sampler.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>

namespace yue2 {

Sampler::Sampler(const SamplerOptions & options) : opt_(options) {}

int32_t Sampler::end_token() const {
    return opt_.phase == Phase::Abc ? proto::ABC_END : proto::MUSIC_END;
}

std::pair<int32_t, int32_t> Sampler::vocab_range() const {
    if (opt_.phase == Phase::Abc) {
        return { 0, std::max(proto::EOD, proto::ABC_END + 1) };
    }
    return { std::min(proto::MUSIC_END, proto::CODEC_OFFSET), std::max(proto::MUSIC_END + 1, proto::CODEC_OFFSET + proto::CODEC_SIZE) };
}

void Sampler::gather(const float * logits, int base, int count, std::vector<Candidate> & out) const {
    out.clear();
    int32_t lo = opt_.phase == Phase::Abc ? 0 : proto::CODEC_OFFSET;
    int32_t hi = opt_.phase == Phase::Abc ? proto::EOD : proto::CODEC_OFFSET + proto::CODEC_SIZE;
    lo         = std::max<int32_t>(lo, base);
    hi         = std::min<int32_t>(hi, base + count);
    out.reserve((size_t) std::max(0, hi - lo) + 1);
    for (int32_t id = lo; id < hi; id++) {
        out.push_back({ id, logits[id - base] });
    }
    const int32_t end = end_token();
    if (step_ >= opt_.sampling.min_tokens && end >= base && end < base + count) {
        out.push_back({ end, logits[end - base] });
    }
}

void Sampler::penalise(std::vector<Candidate> & candidates) const {
    const float penalty = opt_.sampling.repetition_penalty;
    if (penalty == 1.0f || history_.empty()) {
        return;
    }
    size_t window = (size_t) std::max(0, opt_.sampling.penalty_window);
    size_t start  = history_.size() > window ? history_.size() - window : 0;
    if (candidates.empty()) {
        return;
    }
    // gather lays the candidates out as consecutive ids, so a history id maps straight to its slot
    std::vector<int32_t> recent(history_.begin() + (long) start, history_.end());
    std::sort(recent.begin(), recent.end());
    const int32_t first = candidates.front().id;
    for (size_t i = 0; i < recent.size();) {
        size_t j = i;
        while (j < recent.size() && recent[j] == recent[i]) j++;
        int64_t slot = (int64_t) recent[i] - first;
        if (slot >= 0 && slot < (int64_t) candidates.size() && candidates[(size_t) slot].id == recent[i]) {
            Candidate & c     = candidates[(size_t) slot];
            float       alpha = powf(penalty, (float) (j - i));
            c.score           = c.score < 0.0f ? c.score * alpha : c.score / alpha;
        }
        i = j;
    }
}

int32_t Sampler::sample(const float * logits, int base, int count, Rng & rng) {
    std::vector<Candidate> & cand = cand_;
    gather(logits, base, count, cand);
    penalise(cand);
    const Sampling & s = opt_.sampling;

    int32_t chosen;
    if (s.temperature <= 0.0f) {
        chosen = std::max_element(cand.begin(), cand.end(), [](const Candidate & a, const Candidate & b) { return a.score < b.score; })->id;
    } else {
        for (Candidate & c : cand) {
            c.score /= s.temperature;
        }
        // kth best score via a small min heap, cheaper than nth_element over the whole codebook
        size_t              k = std::min<size_t>((size_t) std::max(1, s.top_k), cand.size());
        std::vector<float> & heap = heap_;
        heap.clear();
        for (const Candidate & c : cand) {
            if (heap.size() < k) {
                heap.push_back(c.score);
                std::push_heap(heap.begin(), heap.end(), std::greater<float>());
            } else if (c.score > heap.front()) {
                std::pop_heap(heap.begin(), heap.end(), std::greater<float>());
                heap.back() = c.score;
                std::push_heap(heap.begin(), heap.end(), std::greater<float>());
            }
        }
        float                    threshold = heap.front();
        std::vector<Candidate> & kept      = kept_;
        kept.clear();
        for (const Candidate & c : cand) {
            if (c.score >= threshold) {
                kept.push_back(c);
            }
        }
        std::stable_sort(kept.begin(), kept.end(), [](const Candidate & a, const Candidate & b) { return a.score > b.score; });
        if (s.top_p < 1.0f) {
            float max_score = kept.front().score;
            double total    = 0.0;
            for (const Candidate & c : kept) {
                total += exp((double) (c.score - max_score));
            }
            double cumulative = 0.0;
            size_t keep_min   = opt_.legacy_off ? 3 : 1;
            size_t cutoff     = kept.size();
            for (size_t i = 0; i < kept.size(); i++) {
                double p = exp((double) (kept[i].score - max_score)) / total;
                if (i >= keep_min && cumulative > (double) s.top_p) {
                    cutoff = i;
                    break;
                }
                cumulative += p;
            }
            kept.resize(cutoff);
        }
        std::vector<float> probs(kept.size());
        float              max_score = kept.front().score;
        for (size_t i = 0; i < kept.size(); i++) {
            probs[i] = expf(kept[i].score - max_score);
        }
        chosen = kept[rng.categorical(probs.data(), probs.size())].id;
    }
    step_++;
    if (chosen != end_token()) {
        history_.push_back(chosen);
    }
    return chosen;
}

}  // namespace yue2
