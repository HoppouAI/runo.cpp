#include "yue2/engine.h"

#include "common/log.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>

namespace yue2 {

namespace {

double now_seconds() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

}  // namespace

MotEngine::MotEngine(const MotModel & model, const EngineOptions & options) : model_(model), opt_(options), graph_(model) {
    for (int i = 0; i < 3; i++) {
        caches_.push_back(std::make_unique<KvCache>());
    }
}

bool MotEngine::ready(std::string * err) {
    if (opt_.kv_size < 256) {
        if (err) *err = "kv cache must have at least 256 slots";
        return false;
    }
    return true;
}

void MotEngine::release() {
    for (auto & cache : caches_) {
        cache->free();
    }
    graph_.release();
}

size_t MotEngine::vram_bytes() const {
    size_t total = graph_.buffer_bytes();
    for (const auto & cache : caches_) {
        total += cache->bytes();
    }
    return total;
}

// grows in steps so a long generation does not reallocate every token, capped at kv_size
bool MotEngine::ensure_slots(int index, int slots, std::string * err) {
    KvCache & cache = *caches_[(size_t) index];
    if (slots > opt_.kv_size) {
        if (err) *err = std::to_string(slots) + " slots exceed the KV cache limit of " + std::to_string(opt_.kv_size) + " (raise --ctx)";
        return false;
    }
    if (cache.size() >= slots) {
        return true;
    }
    int rounded = ((slots + 512 + 1023) / 1024) * 1024;
    int target  = std::min(opt_.kv_size, std::max(rounded, cache.size() * 2));
    if (cache.size() == 0) {
        return cache.init(model_.hparams(), target, opt_.kv_type, err);
    }
    return cache.grow(model_.hparams(), target, err);
}

bool MotEngine::reserve(int slots, std::string * err, int cache) {
    return ensure_slots(cache, slots, err);
}

bool MotEngine::prefill_into(KvCache & cache, const std::vector<int32_t> & tokens, bool want_logits, std::vector<float> * logits,
                             const CancelFn & cancelled, std::string * err, int vocab_first, int vocab_count, const std::vector<ActiveSlider> * sliders) {
    cache.clear();
    return append_into(cache, tokens, want_logits, logits, cancelled, err, vocab_first, vocab_count, sliders);
}

bool MotEngine::append_into(KvCache & cache, const std::vector<int32_t> & tokens, bool want_logits, std::vector<float> * logits,
                            const CancelFn & cancelled, std::string * err, int vocab_first, int vocab_count, const std::vector<ActiveSlider> * sliders) {
    int index = 0;
    while (index + 1 < (int) caches_.size() && caches_[(size_t) index].get() != &cache) {
        index++;
    }
    const int base = cache.n_used;
    if (!ensure_slots(index, base + (int) tokens.size(), err)) {
        return false;
    }
    int n = (int) tokens.size();
    for (int start = 0; start < n; start += opt_.ubatch) {
        if (cancelled && cancelled()) {
            if (err) *err = "cancelled";
            return false;
        }
        int                 count = std::min(opt_.ubatch, n - start);
        bool                last  = start + count == n;
        std::vector<MotSeq> seqs{ MotSeq{ &cache, base + start } };
        if (!graph_.forward_ar(seqs, tokens.data() + start, count, (last && want_logits) ? logits : nullptr, vocab_first, vocab_count, sliders)) {
            if (err) *err = "prefill forward failed";
            return false;
        }
    }
    return true;
}

bool MotEngine::prefill(const std::vector<int32_t> & tokens, const CancelFn & cancelled, std::string * err, int cache) {
    return prefill_into(*caches_[(size_t) cache], tokens, false, nullptr, cancelled, err);
}

bool MotEngine::extend(const std::vector<int32_t> & tokens, const CancelFn & cancelled, std::string * err, int cache) {
    return append_into(*caches_[(size_t) cache], tokens, false, nullptr, cancelled, err);
}

bool MotEngine::velocity(const float * x, int n, float t, struct ggml_tensor * pos_embd, std::vector<float> & out, int pos_base, int cache_index) {
    KvCache & cache = *caches_[(size_t) cache_index];
    if (cache.n_used + n > cache.size()) {
        LOG_ERROR("nar chunk of %d frames does not fit after %d cached tokens", n, cache.n_used);
        return false;
    }
    return graph_.forward_nar(cache, cache.n_used, pos_base < 0 ? cache.n_used : pos_base, x, n, t, pos_embd, out);
}

namespace {

// sampling state of one lane, picks happen in the same order as the old single song loop so seeds keep their songs
struct LaneRun {
    const SamplerOptions &       so;
    Rng                          rng;
    Sampler                      sampler;
    int                          first   = 0;
    int                          n_vocab = 0;
    int32_t                      end     = 0;
    bool                         use_cfg = false;
    float                        cfg     = 1.0f;
    bool                         use_text = false;
    float                        text_cfg = 1.0f;
    bool                         split    = false;
    int                          text_cache = 2;
    std::vector<float>           text;
    int                          budget  = 0;
    int                          step    = 0;
    bool                         eos     = false;
    bool                         done    = false;
    int32_t                      feed    = 0;
    int                          cond_cache = 0, uncond_cache = 1;
    std::vector<float>           cond, uncond, mixed, steered, ranked;
    const std::vector<int32_t> * steer = nullptr;
    int                          win = 0, ptr = 0, hits = 0, run = 0;
    float                        bonus = 0.0f, rate = 0.0f;
    double                       bonus_sum = 0.0;

    LaneRun(const SamplerOptions & options, uint64_t seed) : so(options), rng(seed), sampler(options) {
        const auto range = sampler.vocab_range();
        first            = range.first;
        n_vocab          = range.second - range.first;
        end              = sampler.end_token();
        const bool on    = so.steer_bonus != 0.0f || so.steer_teacher > 0.0f;
        steer            = so.steer && on ? so.steer : nullptr;
        win              = std::max(0, so.steer_window);
        bonus            = so.steer_bonus;
        budget           = so.sampling.max_tokens;
    }

    int32_t pick() {
        const float * logits = cond.data();
        if (use_cfg && use_text && split) {
            mixed.resize((size_t) n_vocab);
            for (int i = 0; i < n_vocab; i++) {
                const size_t k = (size_t) i;
                mixed[k]       = uncond[k] + cfg * (text[k] - uncond[k]) + text_cfg * (cond[k] - text[k]);
            }
            logits = mixed.data();
        } else if (use_cfg && use_text) {
            mixed.resize((size_t) n_vocab);
            for (int i = 0; i < n_vocab; i++) {
                const size_t k = (size_t) i;
                mixed[k]       = text[k] + text_cfg * (uncond[k] - text[k]) + cfg * (cond[k] - uncond[k]);
            }
            logits = mixed.data();
        } else if (use_cfg) {
            mixed.resize((size_t) n_vocab);
            for (int i = 0; i < n_vocab; i++) {
                mixed[(size_t) i] = uncond[(size_t) i] + cfg * (cond[(size_t) i] - uncond[(size_t) i]);
            }
            logits = mixed.data();
        }
        const bool teach = steer && so.steer_teacher > 0.0f;
        if (steer) {
            steered.assign(logits, logits + n_vocab);
            float gate = -1e30f;
            if (so.steer_topk > 0 && so.steer_topk < n_vocab) {
                ranked.assign(logits, logits + n_vocab);
                std::nth_element(ranked.begin(), ranked.begin() + (so.steer_topk - 1), ranked.end(), std::greater<float>());
                gate = ranked[(size_t) (so.steer_topk - 1)];
            }
            // teacher mode keeps one pick per source frame, so the song cant end early or run long
            if (teach && end - first >= 0 && end - first < n_vocab && ptr < (int) steer->size()) {
                steered[(size_t) (end - first)] = -1e30f;
            }
            const bool resting = so.steer_run > 0 && run >= so.steer_run;
            for (int j = so.steer_forward ? 0 : -win; j <= win && !resting; j++) {
                int s = ptr + j;
                if (s < 0 || s >= (int) steer->size()) {
                    continue;
                }
                int id = (*steer)[(size_t) s] + proto::CODEC_OFFSET - first;
                if (id >= 0 && id < n_vocab && logits[id] >= gate) {
                    steered[(size_t) id] += bonus / (float) (1 << std::min(std::abs(j), 20));
                }
            }
            logits = steered.data();
        }
        int32_t token = sampler.sample(logits, first, n_vocab, rng);
        if (teach && ptr >= (int) steer->size()) {
            token = end;
        }
        feed = token;
        if (teach && token != end && ptr < (int) steer->size() && rng.uniform() < so.steer_teacher) {
            feed = (*steer)[(size_t) ptr] + proto::CODEC_OFFSET;
        }
        if (steer) {
            const bool matched = ptr < (int) steer->size() && (*steer)[(size_t) ptr] + proto::CODEC_OFFSET == token;
            hits += matched ? 1 : 0;
            if (so.steer_target > 0.0f) {
                rate += ((matched ? 1.0f : 0.0f) - rate) / (float) std::max(1, so.steer_ema);
                bonus = std::max(0.0f, std::min(4.0f * so.steer_bonus, bonus + so.steer_gain * (so.steer_target - rate)));
            }
            bonus_sum += bonus;
            bool copied = false;
            for (int d = 0; d <= win && !copied; d++) {
                const int s = ptr + d;
                copied      = s < (int) steer->size() && (*steer)[(size_t) s] + proto::CODEC_OFFSET == token;
            }
            run      = copied ? run + 1 : 0;
            int next = ptr + 1;
            if (so.steer_follow && !teach) {
                for (int d = 0; d <= win; d++) {
                    int hit = -1;
                    for (int s : { ptr + d, so.steer_forward ? ptr + d : ptr - d }) {
                        if (s >= 0 && s < (int) steer->size() && (*steer)[(size_t) s] + proto::CODEC_OFFSET == token) {
                            hit = s;
                            break;
                        }
                    }
                    if (hit >= 0) {
                        next = hit + 1;
                        break;
                    }
                }
            }
            ptr = next;
        }
        return token;
    }
};

const char * phase_label(Phase phase) {
    return phase == Phase::Abc ? "abc" : "semantic";
}

}  // namespace

int MotEngine::stream_cache(int slot) {
    const int index = slot <= 0 ? 2 : 3 + 3 * MAX_LANES + slot;
    while ((int) caches_.size() <= index) {
        caches_.push_back(std::make_unique<KvCache>());
    }
    return index;
}

void MotEngine::free_cache(int index) {
    if (index >= 0 && index < (int) caches_.size()) caches_[(size_t) index]->free();
}

int MotEngine::lane_cache(int lane, int which) {
    // third runs sit after every lane's pair so the old cache numbers (and cache 2 for streaming) stay put
    int index = which == 2 ? 3 + 2 * (MAX_LANES - 1) + lane : lane == 0 ? which : 3 + 2 * (lane - 1) + which;
    while ((int) caches_.size() <= index) {
        caches_.push_back(std::make_unique<KvCache>());
    }
    return index;
}

bool MotEngine::generate(const std::vector<int32_t> & prefix, const std::vector<int32_t> * negative, float cfg_scale,
                         const SamplerOptions & sampler_options, uint64_t seed, const TokenFn & on_token, const CancelFn & cancelled,
                         std::vector<int32_t> & tokens, GenerateStats & stats, std::string * err) {
    std::vector<GenerateLane> lanes(1);
    lanes[0].prefix    = prefix;
    lanes[0].negative  = negative && cfg_scale != 1.0f ? *negative : std::vector<int32_t>{};
    lanes[0].cfg_scale = cfg_scale;
    lanes[0].sampler   = sampler_options;
    lanes[0].seed      = seed;
    lanes[0].on_token  = on_token;
    bool ok            = generate_batch(lanes, cancelled, err);
    tokens             = std::move(lanes[0].tokens);
    stats              = lanes[0].stats;
    return ok;
}

bool MotEngine::generate_batch(std::vector<GenerateLane> & lanes, const CancelFn & cancelled, std::string * err) {
    const int n = (int) lanes.size();
    if (n == 0) {
        return true;
    }
    if (n > MAX_LANES) {
        if (err) *err = "at most " + std::to_string(MAX_LANES) + " songs can share a batch";
        return false;
    }
    std::vector<std::unique_ptr<LaneRun>> runs;
    for (int i = 0; i < n; i++) {
        GenerateLane & lane = lanes[(size_t) i];
        const int      budget = lane.sampler.sampling.max_tokens;
        if ((int) lane.prefix.size() + budget > opt_.kv_size) {
            if (err) *err = "prefix (" + std::to_string(lane.prefix.size()) + ") plus generation budget (" + std::to_string(budget) +
                            ") exceeds the KV cache limit of " + std::to_string(opt_.kv_size) + " slots";
            return false;
        }
        if (!lane.negative.empty() && (int) lane.negative.size() + budget > opt_.kv_size) {
            if (err) *err = "negative prefix plus generation budget exceeds the KV cache";
            return false;
        }
        if (!lane.text_negative.empty() && (int) lane.text_negative.size() + budget > opt_.kv_size) {
            if (err) *err = "text negative prefix plus generation budget exceeds the KV cache";
            return false;
        }
        if (lane.sampler.phase != lanes[0].sampler.phase) {
            if (err) *err = "every song in a batch has to be in the same phase";
            return false;
        }
        lane.tokens.clear();
        lane.stats               = GenerateStats{};
        lane.stats.prefix_tokens = (int) lane.prefix.size();
        auto run                 = std::make_unique<LaneRun>(lane.sampler, lane.seed);
        run->split               = lane.lyric_split && !lane.negative.empty() && !lane.text_negative.empty();
        run->use_cfg             = !lane.negative.empty() && (lane.cfg_scale != 1.0f || run->split);
        run->cfg                 = lane.cfg_scale;
        run->cond_cache          = lane_cache(i, 0);
        run->uncond_cache        = lane_cache(i, 1);
        run->use_text            = run->use_cfg && !lane.text_negative.empty() && (lane.text_cfg != 1.0f || run->split);
        run->text_cfg            = lane.text_cfg;
        if (run->use_text) {
            run->text_cache = lane_cache(i, 2);
        }
        runs.push_back(std::move(run));
    }
    const Phase phase   = lanes[0].sampler.phase;
    // sliders only shape the writing passes, the renderer's own prefill never sees them
    const std::vector<ActiveSlider> * sliders = lanes[0].sliders.empty() ? nullptr : &lanes[0].sliders;
    if (sliders) {
        for (const ActiveSlider & a : *sliders) {
            LOG_INFO("%s: slider %s at %.2f", phase_label(phase), a.slider->label().c_str(), a.strength);
        }
    }
    const int   first   = runs[0]->first;
    const int   n_vocab = runs[0]->n_vocab;

    double start = now_seconds();
    // clips of one song share the prompt, so later lanes copy the first prefill instead of redoing it
    auto fill = [&](int i, const std::vector<int32_t> & tokens, int cache, std::vector<float> & logits, int which) -> bool {
        for (int j = 0; j < i; j++) {
            const GenerateLane & other = lanes[(size_t) j];
            const LaneRun &      orun  = *runs[(size_t) j];
            const bool same = which == 0 ? other.prefix == tokens : which == 1 ? orun.use_cfg && other.negative == tokens : orun.use_text && other.text_negative == tokens;
            if (!same) {
                continue;
            }
            const int src = which == 0 ? orun.cond_cache : which == 1 ? orun.uncond_cache : orun.text_cache;
            if (!ensure_slots(cache, (int) tokens.size(), err)) {
                return false;
            }
            if (!caches_[(size_t) cache]->copy_prefix_from(*caches_[(size_t) src], (int) tokens.size())) {
                if (err) *err = "failed to share the prompt cache between clips";
                return false;
            }
            logits = which == 0 ? orun.cond : which == 1 ? orun.uncond : orun.text;
            return true;
        }
        return prefill_into(*caches_[(size_t) cache], tokens, true, &logits, cancelled, err, first, n_vocab, sliders);
    };
    for (int i = 0; i < n; i++) {
        LaneRun & run   = *runs[(size_t) i];
        double    t0    = now_seconds();
        if (!fill(i, lanes[(size_t) i].prefix, run.cond_cache, run.cond, 0)) {
            return false;
        }
        if (run.use_cfg && !fill(i, lanes[(size_t) i].negative, run.uncond_cache, run.uncond, 1)) {
            return false;
        }
        if (run.use_text && !fill(i, lanes[(size_t) i].text_negative, run.text_cache, run.text, 2)) {
            return false;
        }
        lanes[(size_t) i].stats.prefill_seconds = now_seconds() - t0;
    }
    const double prefill_seconds = now_seconds() - start;
    if (n == 1) {
        LOG_INFO("%s: prefill %zu tokens in %.2fs", phase_label(phase), lanes[0].prefix.size(), prefill_seconds);
    } else {
        LOG_INFO("%s: prefill %d songs in %.2fs", phase_label(phase), n, prefill_seconds);
    }

    double last_report = now_seconds();
    int    produced    = 0;
    std::vector<float>   logits_out;
    std::vector<MotSeq>  seqs;
    std::vector<int32_t> fed;
    std::vector<int>     owner, slot;
    while (true) {
        if (cancelled && cancelled()) {
            if (err) *err = "cancelled";
            return false;
        }
        seqs.clear();
        fed.clear();
        owner.clear();
        slot.clear();
        for (int i = 0; i < n; i++) {
            LaneRun &      run  = *runs[(size_t) i];
            GenerateLane & lane = lanes[(size_t) i];
            if (run.done) {
                continue;
            }
            if (run.step >= run.budget) {
                run.done = true;
                continue;
            }
            int32_t token = run.pick();
            if (lane.on_token) {
                lane.on_token(phase, token, run.step, run.budget);
            }
            produced++;
            if (token == run.end) {
                run.eos  = true;
                run.done = true;
                continue;
            }
            lane.tokens.push_back(token);
            if (run.step + 1 >= run.budget) {
                run.done = true;
                continue;
            }
            run.step++;
            for (int c = 0; c < (run.use_text ? 3 : run.use_cfg ? 2 : 1); c++) {
                const int cache = c == 0 ? run.cond_cache : c == 1 ? run.uncond_cache : run.text_cache;
                if (!ensure_slots(cache, caches_[(size_t) cache]->n_used + 1, err)) {
                    return false;
                }
                seqs.push_back(MotSeq{ caches_[(size_t) cache].get(), caches_[(size_t) cache]->n_used });
                fed.push_back(run.feed);
                owner.push_back(i);
                slot.push_back(c);
            }
        }
        if (now_seconds() - last_report >= 10.0) {
            last_report   = now_seconds();
            double decode = last_report - start - prefill_seconds;
            LOG_INFO("%s: %d tokens, %.1f tok/s", phase_label(phase), produced, produced / std::max(decode, 1e-6));
        }
        if (seqs.empty()) {
            break;
        }
        if (!graph_.forward_ar(seqs, fed.data(), 1, &logits_out, first, n_vocab, sliders)) {
            if (err) *err = "decode forward failed";
            return false;
        }
        for (size_t s = 0; s < seqs.size(); s++) {
            LaneRun &          run  = *runs[(size_t) owner[s]];
            std::vector<float> & dst = slot[s] == 0 ? run.cond : slot[s] == 1 ? run.uncond : run.text;
            dst.assign(logits_out.begin() + (long) (s * n_vocab), logits_out.begin() + (long) ((s + 1) * n_vocab));
        }
    }
    const double seconds = now_seconds() - start;
    for (int i = 0; i < n; i++) {
        LaneRun &      run  = *runs[(size_t) i];
        GenerateLane & lane = lanes[(size_t) i];
        if (run.steer) {
            LOG_INFO("semantic: %d of %zu picks were the source token at the pointer, pointer ended at %d of %zu, mean bonus %.2f", run.hits, lane.tokens.size(),
                     run.ptr, run.steer->size(), run.bonus_sum / std::max<size_t>(1, lane.tokens.size()));
        }
        lane.stats.output_tokens = (int) lane.tokens.size() + (run.eos ? 1 : 0);
        lane.stats.truncated     = !run.eos;
        lane.stats.seconds       = seconds;
        double decode            = seconds - prefill_seconds;
        LOG_INFO("%s%s: %d tokens in %.1fs (%.1f tok/s decoding, prefill %.1fs)%s", phase_label(phase), n > 1 ? (" " + std::to_string(i + 1)).c_str() : "",
                 lane.stats.output_tokens, seconds, lane.stats.output_tokens / std::max(decode, 1e-6), prefill_seconds, run.eos ? "" : " [truncated]");
    }
    return true;
}

}  // namespace yue2
