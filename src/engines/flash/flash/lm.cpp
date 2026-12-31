// sampling core adapted from ACE-Music-V1-Flash src/cpp/tools/acemusic-lm.cpp (Apache-2.0)
#include "flash/lm.h"
#include "flash/blend.h"
#include "flash/lora.h"

#include "arg.h"
#include "common.h"
#include "gguf.h"
#include "llama.h"
#include "log.h"
#include "speculative.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <random>
#include <stdexcept>
#include <thread>

namespace flash {

namespace {

double seconds_since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

int seek_file(FILE * file, size_t offset) {
#ifdef _WIN32
    return _fseeki64(file, (long long) offset, SEEK_SET);
#else
    return fseeko(file, (off_t) offset, SEEK_SET);
#endif
}

struct Choice {
    llama_token token;
    double      p;
};

typedef std::vector<Choice> Distribution;

struct MarkovHead {
    FILE *             file      = nullptr;
    size_t             w1_offset = 0, w2_offset = 0;
    int                rank  = 0;
    llama_token        first = -1, last = -1;
    std::vector<float> rows;
};

bool               g_common_log      = false;
unsigned long long g_dropped_notices = 0;

void filtered_log(enum ggml_log_level level, const char * text, void * user_data) {
    const bool would_print = g_common_log ? common_log_get_verbosity(level) <= common_log_get_verbosity_thold() : true;
    if (strstr(text, "is not marked as EOG") != nullptr) {
        if (would_print) g_dropped_notices++;
        return;
    }
    if (g_common_log) {
        common_log_default_callback(level, text, user_data);
        return;
    }
    if (level == GGML_LOG_LEVEL_DEBUG || level == GGML_LOG_LEVEL_CONT) return;
    fputs(text, stderr);
    fflush(stderr);
}

constexpr int LANES_PER_SLOT = 4;  // the prompt plus three negative lanes

// one slot's share of a decode, the logits it asked for come back in rows
struct Part {
    std::vector<llama_token>        tok;
    std::vector<llama_pos>          pos;
    std::vector<llama_seq_id>       seq;
    std::vector<int8_t>             want;
    int32_t                         first = 0, count = 0;  // output range, count 0 is the whole vocab
    std::vector<std::vector<float>> rows;
    bool                            ok = false, done = false, taken = false;
    void clear() {
        tok.clear();
        pos.clear();
        seq.clear();
        want.clear();
    }
    void add(llama_token t, llama_pos p, llama_seq_id s, bool w) {
        tok.push_back(t);
        pos.push_back(p);
        seq.push_back(s);
        want.push_back(w ? 1 : 0);
    }
};

// a song's lanes: seq ids base to base + 3
struct Slot {
    int                                   base  = 0;
    bool                                  taken = false;
    std::vector<llama_token>              decoded;
    std::vector<std::vector<llama_token>> decoded_neg;
    bool                                  exact = false;
    ReferenceHide                         hide;
    int                                   hide_width = 0;
    int32_t                               out_first = 0, out_count = 0;
    bool                                  batched = false;  // counted in active
    Part                                  part;
};

constexpr int    MUSIC_TOKENS  = 32768;
constexpr size_t OPENING_MIN   = 512;
constexpr size_t OPENING_BYTES = (size_t) 1 << 30;

// the fixed start of a prompt and the model's state right after it, held in system ram
struct Opening {
    std::vector<llama_token> ids;
    std::vector<uint8_t>     state, draft, draft_extra;
    bool                     ready = false;
    uint64_t                 used  = 0;
    size_t bytes() const { return state.size() + draft.size() + draft_extra.size(); }
};

using FeedFn = std::function<bool(size_t from, size_t to)>;

}  // namespace

struct Lm::Impl {
    llama_model *            vocab_model = nullptr;  // stays when the weights are unloaded so tokenizing keeps working
    LmOptions                opts;
    int                      lane_context = 0;
    std::string              drafter_path;
    llama_model *            model   = nullptr;
    llama_context *          context = nullptr;
    const llama_vocab *      vocab   = nullptr;
    int                      n_vocab = 0, n_batch = 512;
    int                      music_first = -1;
    int                      spare_lanes   = 0;
    common_speculative *     speculative   = nullptr;
    llama_context *          draft_context = nullptr;
    bool                     draft_stale   = false;
    long long                hide_cells    = 0;
    MarkovHead               markov;
    llama_adapter_lora *     lora       = nullptr;
    std::string              lora_path;
    float                    lora_scale = 0.0f;
    bool                     lora_on    = false;
    float                    passes     = 0.0f;
    Blend                    blend;
    common_init_result_ptr             target;
    common_speculative_init_result_ptr drafter;
    std::string              type;

    std::vector<Slot>        slots;
    std::mutex               load_mu;
    std::mutex               slot_mu;
    std::condition_variable  slot_cv;
    std::mutex               ctx_mu;  // every call into the target context holds it
    std::mutex               batch_mu;
    std::condition_variable  batch_cv;
    std::vector<Part *>      waiting;
    int                      active = 0;  // slots inside a batched sample call
    std::mutex               open_mu;
    std::condition_variable  open_cv;
    uint64_t                 open_clock = 0;
    std::vector<std::shared_ptr<Opening>> openings;

    size_t        open_lane(Slot & s, int lane, const std::vector<llama_token> & ids, size_t opening, bool drafted, const FeedFn & feed);
    bool          load_opening(const Opening & o, int seq, bool drafted);
    void          save_opening(Opening & o, int seq, bool drafted);
    void          forget_openings();
    bool          run(Part & p);
    void          decode_parts(const std::vector<Part *> & parts);
    void          reset_slot(Slot & s);
    void          reset_all();
    void          aim_hide(Slot & s, int lane, const std::vector<llama_token> & ids);
    const float * decode_prompt(Slot & s, const std::vector<llama_token> & ids, size_t opening = 0);
    void          distribution(const Recipe & r, const float * logits, const std::vector<llama_token> & stage, Distribution & out) const;
    void          guided_distribution(const Recipe & r, const float * plain, const float * mixed, const std::vector<llama_token> & stage, Distribution & out, std::vector<float> & scratch) const;
    void          set_output_range(Slot & s, const Recipe & r);
    void          prepare_speculative(Slot & s, const std::vector<llama_token> & ids, size_t opening);
    void          markov_open(const std::string & path);
    void          markov_read(size_t offset, llama_token first, size_t count, float * out);
    void          markov_correct(float * logits, llama_token first, llama_token last, llama_token proposed, llama_token assumed);
    SampleResult  sample_plain(Slot & s, const Recipe & r, std::vector<llama_token> ids, const TokenFn & on_token, const CancelFn & cancelled);
    const float * decode_lane(Slot & s, int lane, const std::vector<llama_token> & ids, std::vector<llama_token> & cache, size_t opening);
    SampleResult  sample_guided(Slot & s, const Recipe & r, std::vector<llama_token> ids, const std::vector<Lane> & lanes, const TokenFn & on_token, const CancelFn & cancelled);
    SampleResult  sample_speculative(Slot & s, const Recipe & r, const std::vector<llama_token> & ids, const TokenFn & on_token, const CancelFn & cancelled);
    bool          extend_lane(Slot & s, int lane, const std::vector<llama_token> & ids, std::vector<llama_token> & cache, size_t opening);
    SampleResult  sample_speculative_guided(Slot & s, const Recipe & r, const std::vector<llama_token> & ids, const std::vector<Lane> & lanes, const TokenFn & on_token, const CancelFn & cancelled);
    std::string   piece(llama_token token) const;
    bool          load_weights(std::string * err);
};

static double probability(const Distribution & d, llama_token token) {
    for (auto & choice : d) {
        if (choice.token == token) return choice.p;
    }
    return 0.0;
}

static llama_token pick(const Distribution & d, double point) {
    for (auto & choice : d) {
        point -= choice.p;
        if (point < 0) return choice.token;
    }
    return d.back().token;
}

std::string Lm::Impl::piece(llama_token token) const {
    char      buf[512];
    const int bytes = llama_token_to_piece(vocab, token, buf, sizeof(buf), 0, true);
    return bytes > 0 ? std::string(buf, bytes) : std::string();
}

// waits until every song in a batched sample has a step ready, then one of them decodes them all together
bool Lm::Impl::run(Part & p) {
    std::unique_lock<std::mutex> lock(batch_mu);
    p.done  = false;
    p.taken = false;
    waiting.push_back(&p);
    batch_cv.notify_all();
    const auto since = std::chrono::steady_clock::now();
    while (!p.done) {
        // a song busy with something else for a while does not hold the others back
        if (!p.taken && ((int) waiting.size() >= active || std::chrono::steady_clock::now() - since > std::chrono::milliseconds(20))) {
            std::vector<Part *> parts;
            parts.swap(waiting);
            for (Part * q : parts) q->taken = true;
            lock.unlock();
            decode_parts(parts);
            lock.lock();
            for (Part * q : parts) q->done = true;
            batch_cv.notify_all();
        } else {
            batch_cv.wait_for(lock, std::chrono::milliseconds(2));
        }
    }
    return p.ok;
}

void Lm::Impl::decode_parts(const std::vector<Part *> & parts) {
    std::lock_guard<std::mutex> hold(ctx_mu);
    size_t  total = 0;
    int32_t low = n_vocab, high = -1;
    for (Part * p : parts) {
        total += p->tok.size();
        const int32_t first = p->count ? p->first : 0, last = p->count ? p->first + p->count - 1 : n_vocab - 1;
        low  = std::min(low, first);
        high = std::max(high, last);
    }
    llama_batch batch = llama_batch_init((int) total, 0, 1);
    size_t      at    = 0;
    for (Part * p : parts) {
        for (size_t i = 0; i < p->tok.size(); i++, at++) {
            batch.token[at]     = p->tok[i];
            batch.pos[at]       = p->pos[i];
            batch.n_seq_id[at]  = 1;
            batch.seq_id[at][0] = p->seq[i];
            batch.logits[at]    = p->want[i];
        }
    }
    batch.n_tokens = (int) total;
    llama_set_output_range(context, low == 0 && high == n_vocab - 1 ? 0 : low, low == 0 && high == n_vocab - 1 ? 0 : high - low + 1);
    const bool ok = llama_decode(context, batch) == 0;
    llama_batch_free(batch);
    if (!ok && parts.size() > 1) fprintf(stderr, "[LM] a shared decode of %zu songs failed\n", parts.size());
    at = 0;
    for (Part * p : parts) {
        p->ok        = ok;
        size_t wants = 0;
        for (size_t i = 0; i < p->tok.size(); i++, at++) {
            if (!p->want[i] || !ok) continue;
            if (p->rows.size() <= wants) p->rows.emplace_back();
            std::vector<float> & row = p->rows[wants++];
            if ((int) row.size() != n_vocab) row.assign(n_vocab, 0.0f);
            const float * src   = llama_get_logits_ith(context, (int32_t) at);
            const int32_t first = p->count ? p->first : 0, count = p->count ? p->count : n_vocab;
            std::copy(src + first, src + first + count, row.begin() + first);
        }
    }
}

void Lm::Impl::reset_slot(Slot & s) {
    std::lock_guard<std::mutex> hold(ctx_mu);
    for (int lane = 0; lane < LANES_PER_SLOT; lane++) {
        if (!llama_memory_seq_rm(llama_get_memory(context), s.base + lane, -1, -1)) throw std::runtime_error("the language model cannot reset one lane");
    }
    s.decoded.clear();
    for (auto & cache : s.decoded_neg) cache.clear();
    s.exact = true;
}

void Lm::Impl::reset_all() {
    for (Slot & s : slots) {
        s.decoded.clear();
        for (auto & cache : s.decoded_neg) cache.clear();
        s.exact = false;
    }
}

// the reference is the first run of music tokens that something else follows, the stage writes from the prompt's end
void Lm::Impl::aim_hide(Slot & s, int lane, const std::vector<llama_token> & ids) {
    const ReferenceHide & hide  = s.hide;
    auto                  music = [&](llama_token t) { return t >= hide.first && t <= hide.last; };
    size_t                p0 = 0, p1 = 0;
    if (hide.frames > 0 && hide.expected > 0 && hide.first >= 0) {
        while (p0 < ids.size() && !music(ids[p0])) p0++;
        p1 = p0;
        while (p1 < ids.size() && music(ids[p1])) p1++;
    }
    std::lock_guard<std::mutex> hold(ctx_mu);
    if (p1 == p0 || p1 == ids.size()) {
        llama_hide_span_set(s.base + lane, 0, 0, 0, 0.0f, 0);
        return;
    }
    size_t q0 = ids.size();
    while (q0 > p1 && music(ids[q0 - 1])) q0--;
    llama_hide_span_set(s.base + lane, (int32_t) p0, (int32_t) p1, (int32_t) q0, (float) (p1 - p0) / (float) hide.expected, hide.frames);
    fprintf(stderr, "[LM] lane %d hides %d frames around the matching spot of the reference at %zu to %zu\n", s.base + lane, hide.frames, p0, p1);
}

void Lm::Impl::forget_openings() {
    {
        std::lock_guard<std::mutex> lock(open_mu);
        openings.clear();
    }
    open_cv.notify_all();
}

bool Lm::Impl::load_opening(const Opening & o, int seq, bool drafted) {
    std::lock_guard<std::mutex> hold(ctx_mu);
    bool ok = llama_state_seq_set_data(context, o.state.data(), o.state.size(), seq) != 0;
    if (ok && drafted) {
        ok = llama_state_seq_set_data(draft_context, o.draft.data(), o.draft.size(), 0) != 0;
        if (ok && !o.draft_extra.empty()) common_speculative_set_state(speculative, 0, o.draft_extra);
    }
    return ok;
}

void Lm::Impl::save_opening(Opening & o, int seq, bool drafted) {
    std::lock_guard<std::mutex> hold(ctx_mu);
    auto take = [](llama_context * from, int id, std::vector<uint8_t> & into) {
        into.resize(llama_state_seq_get_size(from, id));
        if (into.empty() || llama_state_seq_get_data(from, into.data(), into.size(), id) != into.size()) throw std::runtime_error("cannot copy the state out");
    };
    take(context, seq, o.state);
    if (drafted) {
        take(draft_context, 0, o.draft);
        if (!common_speculative_get_state(speculative, 0, o.draft_extra)) o.draft_extra.clear();
    }
}

// fills an empty lane with the prompt's opening and returns how many tokens went in, 0 leaves the reading to the caller
size_t Lm::Impl::open_lane(Slot & s, int lane, const std::vector<llama_token> & ids, size_t opening, bool drafted, const FeedFn & feed) {
    if (opening < OPENING_MIN || opening > ids.size()) return 0;
    const int                      seq = s.base + lane;
    const std::vector<llama_token> head(ids.begin(), ids.begin() + opening);
    const auto                     started = std::chrono::steady_clock::now();
    std::shared_ptr<Opening>       mine;
    bool                           known = false;
    {
        std::unique_lock<std::mutex> lock(open_mu);
        for (;;) {
            auto at = std::find_if(openings.begin(), openings.end(), [&](const std::shared_ptr<Opening> & o) { return o->ids == head; });
            if (at == openings.end()) break;
            if (!(*at)->ready) {
                // the song reading it should not wait for this one's steps
                auto count = [&](int by) {
                    if (!s.batched) return;
                    std::lock_guard<std::mutex> batch(batch_mu);
                    active += by;
                    batch_cv.notify_all();
                };
                count(-1);
                open_cv.wait(lock);
                count(1);
                continue;
            }
            if (drafted && (*at)->draft.empty()) {
                openings.erase(at);
                break;
            }
            mine  = *at;
            known = true;
            break;
        }
        if (!mine) {
            mine      = std::make_shared<Opening>();
            mine->ids = head;
            openings.push_back(mine);
        }
        mine->used = ++open_clock;
    }
    auto drop = [&] {
        {
            std::lock_guard<std::mutex> lock(open_mu);
            openings.erase(std::remove(openings.begin(), openings.end(), mine), openings.end());
        }
        open_cv.notify_all();
    };
    auto wipe = [&] {
        std::lock_guard<std::mutex> hold(ctx_mu);
        if (!llama_memory_seq_rm(llama_get_memory(context), seq, -1, -1)) throw std::runtime_error("the language model cannot reset one lane");
        if (drafted) llama_memory_clear(llama_get_memory(draft_context), true);
    };
    if (known) {
        if (load_opening(*mine, seq, drafted)) {
            fprintf(stderr, "[LM] lane %d took a kept prompt of %zu tokens in %.2f s\n", seq, opening, seconds_since(started));
            return opening;
        }
        fprintf(stderr, "[LM] lane %d could not load a kept prompt, reading it again\n", seq);
        drop();
        wipe();
        return 0;
    }
    try {
        if (!feed(0, opening)) {
            drop();
            wipe();
            return 0;
        }
    } catch (...) {
        drop();
        throw;
    }
    const double read = seconds_since(started);
    try {
        save_opening(*mine, seq, drafted);
    } catch (const std::exception & e) {
        fprintf(stderr, "[LM] a prompt of %zu tokens was not kept: %s\n", opening, e.what());
        drop();
        return opening;
    }
    size_t held = 0, count = 0;
    {
        std::lock_guard<std::mutex> lock(open_mu);
        mine->ready = true;
        for (;;) {
            held  = 0;
            count = 0;
            auto oldest = openings.end();
            for (auto at = openings.begin(); at != openings.end(); ++at) {
                if (!(*at)->ready) continue;
                held += (*at)->bytes();
                count++;
                if (*at != mine && (oldest == openings.end() || (*at)->used < (*oldest)->used)) oldest = at;
            }
            if (held <= OPENING_BYTES || oldest == openings.end()) break;
            openings.erase(oldest);
        }
    }
    open_cv.notify_all();
    fprintf(stderr, "[LM] lane %d read a prompt of %zu tokens in %.2f s and kept it in %.2f s, %zu kept, %zu MB\n", seq, opening, read, seconds_since(started) - read, count, held >> 20);
    return opening;
}

const float * Lm::Impl::decode_prompt(Slot & s, const std::vector<llama_token> & ids, size_t opening) {
    size_t shared = 0;
    if (s.exact) {
        while (shared < s.decoded.size() && shared < ids.size() && s.decoded[shared] == ids[shared]) shared++;
    }
    // the recurrent layers cant roll back, so anything but an extension starts over
    if (!s.exact || shared < s.decoded.size() || shared == ids.size()) {
        reset_slot(s);
        shared = 0;
    }
    Part & p = s.part;
    p.first  = s.out_first;
    p.count  = s.out_count;
    auto feed = [&](size_t from, size_t to) {
        for (size_t start = from; start < to; start += n_batch) {
            const size_t count = std::min(to - start, (size_t) n_batch);
            p.clear();
            for (size_t i = 0; i < count; i++) p.add(ids[start + i], (llama_pos) (start + i), s.base, start + i + 1 == ids.size());
            if (!run(p)) {
                fprintf(stderr, "[LM] decode failed at token %zu\n", start);
                return false;
            }
        }
        return true;
    };
    if (shared == 0) shared = open_lane(s, 0, ids, std::min(opening, ids.size() - 1), false, feed);
    if (!feed(shared, ids.size())) {
        s.exact = false;
        return nullptr;
    }
    s.decoded = ids;
    s.exact   = true;
    return p.rows[0].data();
}

void Lm::Impl::distribution(const Recipe & r, const float * logits, const std::vector<llama_token> & stage, Distribution & out) const {
    std::vector<std::pair<llama_token, float>> penalized;
    if (r.window > 0 && r.penalty != 1.0) {
        const size_t from = stage.size() > (size_t) r.window ? stage.size() - r.window : 0;
        for (size_t i = from; i < stage.size(); i++) {
            const llama_token id = stage[i];
            if (std::find_if(penalized.begin(), penalized.end(), [&](auto & entry) { return entry.first == id; }) == penalized.end()) {
                const double factor = std::pow(r.penalty, (double) std::count(stage.begin() + from, stage.end(), id));
                penalized.emplace_back(id, (float) (logits[id] < 0 ? logits[id] * factor : logits[id] / factor));
            }
        }
    }
    const int                                  top_k = r.top_k > 0 ? r.top_k : n_vocab;
    std::vector<std::pair<float, llama_token>> heap;
    heap.reserve((size_t) top_k + 1);
    auto offer = [&](llama_token id) {
        float value = logits[id];
        if ((int) heap.size() == top_k && value <= heap.front().first) return;
        for (auto & entry : penalized) {
            if (entry.first == id) value = entry.second;
        }
        if ((int) heap.size() < top_k) {
            heap.emplace_back(value, id);
            std::push_heap(heap.begin(), heap.end(), std::greater<>());
        } else if (value > heap.front().first) {
            std::pop_heap(heap.begin(), heap.end(), std::greater<>());
            heap.back() = { value, id };
            std::push_heap(heap.begin(), heap.end(), std::greater<>());
        }
    };
    if (r.allow_first >= 0) {
        for (llama_token id = r.allow_first; id <= r.allow_last; id++) offer(id);
        for (int id : r.stops) offer(id);
    } else {
        const llama_token blocked = r.block_first >= 0 ? r.block_first : n_vocab;
        for (llama_token id = 0; id < blocked; id++) offer(id);
        for (llama_token id = r.block_first >= 0 ? r.block_last + 1 : n_vocab; id < n_vocab; id++) offer(id);
    }
    std::sort(heap.begin(), heap.end(), std::greater<>());
    out.clear();
    double total = 0;
    for (auto & entry : heap) {
        out.push_back({ entry.second, std::exp(((double) entry.first - heap[0].first) / r.temperature) });
        total += out.back().p;
    }
    double kept = 0;
    size_t size = 0;
    while (size < out.size() && kept < r.top_p * total) kept += out[size++].p;
    out.resize(size);
    for (auto & choice : out) choice.p /= kept;
}

// candidates come from the plain lane, so strong weights cant drag in tokens the model itself finds unlikely
void Lm::Impl::guided_distribution(const Recipe & r, const float * plain, const float * mixed, const std::vector<llama_token> & stage, Distribution & out, std::vector<float> & scratch) const {
    if (!r.guide_within) return distribution(r, mixed, stage, out);
    Distribution allowed;
    distribution(r, plain, stage, allowed);
    if (scratch.size() != (size_t) n_vocab) scratch.assign(n_vocab, -1e30f);
    for (auto & choice : allowed) scratch[choice.token] = mixed[choice.token];
    distribution(r, scratch.data(), stage, out);
    for (auto & choice : allowed) scratch[choice.token] = -1e30f;
    Distribution kept;
    for (auto & choice : out)
        if (choice.p > 0) kept.push_back(choice);
    if (!kept.empty()) out.swap(kept);
}

void Lm::Impl::set_output_range(Slot & s, const Recipe & r) {
    int32_t first = 0, count = 0;
    if (r.allow_first >= 0) {
        llama_token low = r.allow_first, high = r.allow_last;
        for (int id : r.stops) {
            low  = std::min(low, (llama_token) id);
            high = std::max(high, (llama_token) id);
        }
        first = low;
        count = high - low + 1;
    } else if (r.block_first >= 0 && r.block_last == n_vocab - 1) {
        count = r.block_first;
    }
    s.out_first = first;
    s.out_count = count;
}

SampleResult Lm::Impl::sample_plain(Slot & s, const Recipe & r, std::vector<llama_token> ids, const TokenFn & on_token, const CancelFn & cancelled) {
    std::vector<llama_token>               stage(ids.end() - r.history, ids.end());
    std::mt19937_64                        random(r.seed);
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    Distribution                           choices;
    SampleResult                           result;
    bool                                   halted = false;
    set_output_range(s, r);
    aim_hide(s, 0, ids);
    const float * logits = decode_prompt(s, ids, r.opening);
    for (int produced = 0;; produced++) {
        if (!logits) {
            result.end = SampleEnd::Halted;
            break;
        }
        if (produced == r.limit) {
            result.end = SampleEnd::Length;
            break;
        }
        if (cancelled && cancelled()) {
            result.end = SampleEnd::Paused;
            break;
        }
        if (halted) {
            result.end = SampleEnd::Halted;
            break;
        }
        distribution(r, logits, stage, choices);
        const llama_token token = pick(choices, uniform(random));
        if (std::find(r.stops.begin(), r.stops.end(), token) != r.stops.end()) {
            result.end     = SampleEnd::Stop;
            result.stop_id = token;
            break;
        }
        if (!on_token(token, piece(token))) halted = true;
        stage.push_back(token);
        ids.push_back(token);
        logits = decode_prompt(s, ids);
    }
    return result;
}

const float * Lm::Impl::decode_lane(Slot & s, int lane, const std::vector<llama_token> & ids, std::vector<llama_token> & cache, size_t opening) {
    aim_hide(s, lane, ids);
    size_t shared = 0;
    while (shared < cache.size() && shared < ids.size() && cache[shared] == ids[shared]) shared++;
    if (shared < cache.size() || shared == ids.size()) {
        std::lock_guard<std::mutex> hold(ctx_mu);
        if (!llama_memory_seq_rm(llama_get_memory(context), s.base + lane, -1, -1)) throw std::runtime_error("the language model cannot reset one lane");
        cache.clear();
        shared = 0;
    }
    Part & p = s.part;
    p.first  = s.out_first;
    p.count  = s.out_count;
    auto feed = [&](size_t from, size_t to) {
        for (size_t start = from; start < to; start += n_batch) {
            const size_t count = std::min(to - start, (size_t) n_batch);
            p.clear();
            for (size_t i = 0; i < count; i++) p.add(ids[start + i], (llama_pos) (start + i), s.base + lane, start + i + 1 == ids.size());
            if (!run(p)) {
                fprintf(stderr, "[LM] lane %d decode failed at token %zu\n", s.base + lane, start);
                return false;
            }
        }
        return true;
    };
    if (shared == 0) shared = open_lane(s, lane, ids, std::min(opening, ids.size() - 1), false, feed);
    if (!feed(shared, ids.size())) {
        cache.clear();
        s.exact = false;
        return nullptr;
    }
    cache = ids;
    return p.rows[0].data();
}

// the prompt lane plus negative lanes, mixed as prompt + sum of (scale - 1) * (prompt - negative)
SampleResult Lm::Impl::sample_guided(Slot & s, const Recipe & r, std::vector<llama_token> ids, const std::vector<Lane> & lanes, const TokenFn & on_token, const CancelFn & cancelled) {
    const int count = (int) lanes.size();
    std::vector<llama_token>               stage(ids.end() - r.history, ids.end());
    std::mt19937_64                        random(r.seed);
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    Distribution                           choices;
    SampleResult                           result;
    bool                                   halted = false;
    set_output_range(s, r);
    if (!s.exact) reset_slot(s);
    // only these rows of the head are computed
    llama_token low = 0, high = n_vocab - 1;
    if (r.allow_first >= 0) {
        low  = r.allow_first;
        high = r.allow_last;
        for (int id : r.stops) {
            low  = std::min(low, (llama_token) id);
            high = std::max(high, (llama_token) id);
        }
    } else if (r.block_first >= 0 && r.block_last == n_vocab - 1) {
        high = r.block_first - 1;
    }
    std::vector<float> mixed(n_vocab), held(n_vocab), scratch;
    const float *      plain = held.data();
    auto push = [&](int lane, const float * with, const float * without) {
        const float g = (float) (lanes[lane].live ? *lanes[lane].live : lanes[lane].scale) - 1.0f;
        if (g == 0.0f) return;
        for (llama_token id = low; id <= high; id++) mixed[id] += g * (with[id] - without[id]);
    };
    const float * with = decode_lane(s, 0, ids, s.decoded, r.opening);
    bool          ok   = with != nullptr;
    if (ok) {
        std::copy(with + low, with + high + 1, held.begin() + low);
        std::copy(with + low, with + high + 1, mixed.begin() + low);
        for (int lane = 0; lane < count && ok; lane++) {
            const std::vector<llama_token> neg(lanes[lane].ids.begin(), lanes[lane].ids.end());
            const float *                  without = decode_lane(s, lane + 1, neg, s.decoded_neg[lane], lanes[lane].opening);
            ok                                     = without != nullptr;
            if (ok) push(lane, held.data(), without);
        }
    }
    Part & p = s.part;
    for (int produced = 0;; produced++) {
        if (!ok) {
            result.end = SampleEnd::Halted;
            break;
        }
        if (produced == r.limit) {
            result.end = SampleEnd::Length;
            break;
        }
        if (cancelled && cancelled()) {
            result.end = SampleEnd::Paused;
            break;
        }
        if (halted) {
            result.end = SampleEnd::Halted;
            break;
        }
        guided_distribution(r, plain, mixed.data(), stage, choices, scratch);
        const llama_token token = pick(choices, uniform(random));
        if (std::find(r.stops.begin(), r.stops.end(), token) != r.stops.end()) {
            result.end     = SampleEnd::Stop;
            result.stop_id = token;
            break;
        }
        if (!on_token(token, piece(token))) halted = true;
        stage.push_back(token);
        p.clear();
        p.first = s.out_first;
        p.count = s.out_count;
        for (int lane = 0; lane <= count; lane++) p.add(token, (llama_pos) (lane == 0 ? s.decoded.size() : s.decoded_neg[lane - 1].size()), s.base + lane, true);
        if (!run(p)) {
            fprintf(stderr, "[LM] guided decode failed at token %zu\n", s.decoded.size());
            s.exact = false;
            ok      = false;
            continue;
        }
        s.decoded.push_back(token);
        const float * prompt = p.rows[0].data();
        plain                = prompt;
        std::copy(prompt + low, prompt + high + 1, mixed.begin() + low);
        for (int lane = 0; lane < count; lane++) {
            s.decoded_neg[lane].push_back(token);
            push(lane, prompt, p.rows[lane + 1].data());
        }
    }
    return result;
}

// only slot 0 drafts, the drafter context holds one sequence
void Lm::Impl::prepare_speculative(Slot & s, const std::vector<llama_token> & ids, size_t opening) {
    const std::vector<llama_token> prompt(ids.begin(), ids.end() - 1);
    const bool extends = !draft_stale && s.exact && s.decoded.size() <= prompt.size() && std::equal(s.decoded.begin(), s.decoded.end(), prompt.begin());
    if (!extends) {
        reset_slot(s);
        llama_memory_clear(llama_get_memory(draft_context), true);
    }
    draft_stale = false;
    auto feed = [&](size_t from, size_t to) {
        std::lock_guard<std::mutex> hold(ctx_mu);
        llama_set_output_range(context, s.out_first, s.out_count);
        common_batch batch(context);
        for (size_t start = from; start < to; start += n_batch) {
            batch.clear();
            for (size_t i = start; i < std::min(to, start + n_batch); i++) batch.add(prompt[i], (llama_pos) i, 0, false);
            if (llama_process(context, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
                fprintf(stderr, "[LM] decode failed at token %zu\n", start);
                return false;
            }
            common_speculative_process(speculative, batch);
        }
        return true;
    };
    size_t have = s.decoded.size();
    if (have == 0) have = open_lane(s, 0, prompt, std::min(opening, prompt.size()), true, feed);
    if (!feed(have, prompt.size())) throw std::runtime_error("the language model could not read the prompt");
    std::lock_guard<std::mutex> hold(ctx_mu);
    s.decoded = prompt;
    s.exact   = true;
    common_speculative_begin(speculative, 0, s.decoded);
}

void Lm::Impl::markov_open(const std::string & path) {
    struct gguf_init_params params = { true, nullptr };
    struct gguf_context *   gguf   = gguf_init_from_file(path.c_str(), params);
    const size_t            data   = gguf_get_data_offset(gguf);
    const int64_t           w1     = gguf_find_tensor(gguf, "markov_w1.weight");
    const int64_t           w2     = gguf_find_tensor(gguf, "markov_w2.weight");
    markov.w1_offset               = data + gguf_get_tensor_offset(gguf, w1);
    markov.w2_offset               = data + gguf_get_tensor_offset(gguf, w2);
    markov.rank                    = (int) (gguf_get_tensor_size(gguf, w1) / sizeof(ggml_fp16_t) / n_vocab);
    gguf_free(gguf);
    markov.file = fopen(path.c_str(), "rb");
}

void Lm::Impl::markov_read(size_t offset, llama_token first, size_t count, float * out) {
    std::vector<ggml_fp16_t> half(count * markov.rank);
    seek_file(markov.file, offset + (size_t) first * markov.rank * sizeof(ggml_fp16_t));
    const size_t got = fread(half.data(), sizeof(ggml_fp16_t), half.size(), markov.file);
    (void) got;
    ggml_fp16_to_fp32_row(half.data(), out, (int64_t) half.size());
}

void Lm::Impl::markov_correct(float * logits, llama_token first, llama_token last, llama_token proposed, llama_token assumed) {
    if (markov.first != first || markov.last != last) {
        markov.rows.resize((size_t) (last - first + 1) * markov.rank);
        markov_read(markov.w2_offset, first, (size_t) (last - first + 1), markov.rows.data());
        markov.first = first;
        markov.last  = last;
    }
    std::vector<float> change(markov.rank), other(markov.rank);
    markov_read(markov.w1_offset, proposed, 1, change.data());
    markov_read(markov.w1_offset, assumed, 1, other.data());
    for (int i = 0; i < markov.rank; i++) change[i] -= other[i];
    for (llama_token id = first; id <= last; id++) {
        const float * row    = markov.rows.data() + (size_t) (id - first) * markov.rank;
        float         sum[8] = { 0 };
        for (int i = 0; i < markov.rank; i += 8) {
            for (int k = 0; k < 8; k++) sum[k] += row[i + k] * change[i + k];
        }
        logits[id] += ((sum[0] + sum[1]) + (sum[2] + sum[3])) + ((sum[4] + sum[5]) + (sum[6] + sum[7]));
    }
}

SampleResult Lm::Impl::sample_speculative(Slot & s, const Recipe & r, const std::vector<llama_token> & ids, const TokenFn & on_token, const CancelFn & cancelled) {
    std::vector<llama_token>               stage(ids.end() - r.history, ids.end());
    std::mt19937_64                        random(r.seed);
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    SampleResult                           result;
    bool                                   halted = false;

    set_output_range(s, r);
    llama_set_output_range(draft_context, s.out_first, s.out_count);
    prepare_speculative(s, ids, r.opening);
    llama_tokens              prompt  = s.decoded;
    llama_token               id_last = ids.back();
    int                       n_past  = (int) prompt.size();
    int                       produced = 0;
    llama_tokens              greedy;
    common_batch              batch(context);
    std::vector<float>        corrected(n_vocab);
    std::vector<Distribution> q;
    Distribution              p;

    while (true) {
        SampleEnd end;
        bool      ending = true;
        if (produced == r.limit) end = SampleEnd::Length;
        else if (cancelled && cancelled()) end = SampleEnd::Paused;
        else if (halted) end = SampleEnd::Halted;
        else ending = false;
        if (ending) {
            s.decoded  = prompt;
            result.end = end;
            return result;
        }
        // another song may share the context, so a whole draft and check runs under the lock
        std::unique_lock<std::mutex> hold(ctx_mu);
        llama_set_output_range(context, s.out_first, s.out_count);
        greedy.clear();
        if (r.draft > 0) {
            common_speculative_get_draft_params(speculative, 0) = {
                /* .drafting = */ true,
                /* .n_max    = */ std::max(1, std::min(r.draft, r.limit - produced - 1)),
                /* .pos0     = */ n_past,
                /* .id_last  = */ id_last,
                /* .prompt   = */ &prompt,
                /* .result   = */ &greedy,
            };
            common_speculative_draft(speculative);
            llama_memory_seq_rm(llama_get_memory(draft_context), 0, n_past, -1);
        }
        std::vector<llama_token> proposed, seen = stage;
        q.resize(greedy.size());
        for (size_t j = 0; j < greedy.size(); j++) {
            const float * logits = llama_get_logits_ith(draft_context, (int32_t) j);
            if (j > 0 && proposed[j - 1] != greedy[j - 1] && r.allow_first >= 0) {
                std::copy(logits, logits + n_vocab, corrected.begin());
                markov_correct(corrected.data(), r.allow_first, r.allow_last, proposed[j - 1], greedy[j - 1]);
                logits = corrected.data();
            }
            distribution(r, logits, seen, q[j]);
            proposed.push_back(pick(q[j], uniform(random)));
            seen.push_back(proposed.back());
        }
        batch.clear();
        batch.add(id_last, n_past++, 0, true);
        for (size_t j = 0; j < proposed.size(); j++) batch.add(proposed[j], (llama_pos) (n_past + j), 0, true);
        llama_process(context, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        common_speculative_process(speculative, batch);

        std::vector<llama_token> drawn;
        seen = stage;
        for (size_t j = 0; j <= proposed.size(); j++) {
            distribution(r, llama_get_logits_ith(context, (int32_t) j), seen, p);
            if (j == proposed.size()) {
                drawn.push_back(pick(p, uniform(random)));
                break;
            }
            const double target = probability(p, proposed[j]), draft = probability(q[j], proposed[j]);
            if (uniform(random) * draft < target) {
                drawn.push_back(proposed[j]);
                seen.push_back(proposed[j]);
                continue;
            }
            Distribution rest;
            double       total = 0;
            for (auto & choice : p) {
                const double extra = choice.p - probability(q[j], choice.token);
                if (extra > 0) {
                    rest.push_back({ choice.token, extra });
                    total += extra;
                }
            }
            for (auto & choice : rest) choice.p /= total;
            drawn.push_back(pick(rest, uniform(random)));
            break;
        }
        const int held = (int) drawn.size() - 1;
        common_speculative_accept(speculative, 0, (uint16_t) held);
        n_past += held;
        llama_memory_seq_rm(llama_get_memory(context), 0, n_past, -1);
        llama_memory_seq_rm(llama_get_memory(draft_context), 0, n_past, -1);
        hold.unlock();

        for (size_t i = 0; i < drawn.size(); i++) {
            const bool stop = std::find(r.stops.begin(), r.stops.end(), drawn[i]) != r.stops.end();
            if (stop || produced == r.limit) {
                result.end = stop ? SampleEnd::Stop : SampleEnd::Length;
                if (stop) result.stop_id = drawn[i];
                s.exact = false;
                return result;
            }
            prompt.push_back(id_last);
            id_last = drawn[i];
            stage.push_back(drawn[i]);
            if (!halted && !on_token(drawn[i], piece(drawn[i]))) halted = true;
            produced++;
        }
    }
}

bool Lm::Impl::extend_lane(Slot & s, int lane, const std::vector<llama_token> & ids, std::vector<llama_token> & cache, size_t opening) {
    aim_hide(s, lane, ids);
    size_t shared = 0;
    while (shared < cache.size() && shared < ids.size() && cache[shared] == ids[shared]) shared++;
    if (shared < cache.size()) {
        std::lock_guard<std::mutex> hold(ctx_mu);
        if (!llama_memory_seq_rm(llama_get_memory(context), s.base + lane, -1, -1)) throw std::runtime_error("the language model cannot reset one lane");
        cache.clear();
        shared = 0;
    }
    auto feed = [&](size_t from, size_t to) {
        std::lock_guard<std::mutex> hold(ctx_mu);
        common_batch                batch(context);
        for (size_t start = from; start < to; start += n_batch) {
            batch.clear();
            for (size_t i = start; i < std::min(to, start + n_batch); i++) batch.add(ids[i], (llama_pos) i, s.base + lane, false);
            if (llama_process(context, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
                fprintf(stderr, "[LM] lane %d decode failed at token %zu\n", s.base + lane, start);
                return false;
            }
        }
        return true;
    };
    if (shared == 0) shared = open_lane(s, lane, ids, std::min(opening, ids.size()), false, feed);
    if (!feed(shared, ids.size())) {
        cache.clear();
        return false;
    }
    cache = ids;
    return true;
}

// drafted tokens are checked against the guided mix, so the output follows the same distribution as sample_guided
SampleResult Lm::Impl::sample_speculative_guided(Slot & s, const Recipe & r, const std::vector<llama_token> & ids, const std::vector<Lane> & lanes, const TokenFn & on_token, const CancelFn & cancelled) {
    const int                              count = (int) lanes.size();
    std::vector<llama_token>               stage(ids.end() - r.history, ids.end());
    std::mt19937_64                        random(r.seed);
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    SampleResult                           result;
    bool                                   halted  = false;
    long long                              drafted = 0, kept = 0;
    auto finish = [&](SampleEnd end) {
        result.end = end;
        if (drafted) fprintf(stderr, "[LM] guided draft kept %lld of %lld proposed tokens with %d lanes\n", kept, drafted, count);
        return result;
    };

    set_output_range(s, r);
    llama_set_output_range(draft_context, s.out_first, s.out_count);
    prepare_speculative(s, ids, r.opening);
    llama_token low = 0, high = n_vocab - 1;
    if (r.allow_first >= 0) {
        low  = r.allow_first;
        high = r.allow_last;
        for (int id : r.stops) {
            low  = std::min(low, (llama_token) id);
            high = std::max(high, (llama_token) id);
        }
    } else if (r.block_first >= 0 && r.block_last == n_vocab - 1) {
        high = r.block_first - 1;
    }
    const size_t width = (size_t) (high - low + 1);
    // each negative lane holds its prompt minus the last token, that one goes in with the first step like the main lane's
    std::vector<int>         neg_past(count);
    std::vector<llama_token> neg_last(count);
    for (int lane = 0; lane < count; lane++) {
        const std::vector<llama_token> neg(lanes[lane].ids.begin(), lanes[lane].ids.end() - 1);
        if (!extend_lane(s, lane + 1, neg, s.decoded_neg[lane], lanes[lane].opening)) {
            s.exact = false;
            return finish(SampleEnd::Halted);
        }
        neg_past[lane] = (int) neg.size();
        neg_last[lane] = lanes[lane].ids.back();
    }

    llama_tokens              prompt   = s.decoded;
    llama_token               id_last  = ids.back();
    int                       n_past   = (int) prompt.size();
    int                       produced = 0;
    llama_tokens              greedy;
    common_batch              batch(context);
    std::vector<float>        corrected(n_vocab), mixed(n_vocab), scratch;
    std::vector<Distribution> q;
    Distribution              p;

    while (true) {
        if (produced == r.limit) {
            s.decoded = prompt;
            return finish(SampleEnd::Length);
        }
        if (cancelled && cancelled()) {
            s.decoded = prompt;
            return finish(SampleEnd::Paused);
        }
        if (halted) {
            s.decoded = prompt;
            return finish(SampleEnd::Halted);
        }
        std::unique_lock<std::mutex> hold(ctx_mu);
        llama_set_output_range(context, s.out_first, s.out_count);
        greedy.clear();
        common_speculative_get_draft_params(speculative, 0) = {
            /* .drafting = */ true,
            /* .n_max    = */ std::max(1, std::min(r.draft, r.limit - produced - 1)),
            /* .pos0     = */ n_past,
            /* .id_last  = */ id_last,
            /* .prompt   = */ &prompt,
            /* .result   = */ &greedy,
        };
        common_speculative_draft(speculative);
        llama_memory_seq_rm(llama_get_memory(draft_context), 0, n_past, -1);
        std::vector<llama_token> proposed, seen = stage;
        q.resize(greedy.size());
        for (size_t j = 0; j < greedy.size(); j++) {
            const float * logits = llama_get_logits_ith(draft_context, (int32_t) j);
            if (j > 0 && proposed[j - 1] != greedy[j - 1] && r.allow_first >= 0) {
                std::copy(logits, logits + n_vocab, corrected.begin());
                markov_correct(corrected.data(), r.allow_first, r.allow_last, proposed[j - 1], greedy[j - 1]);
                logits = corrected.data();
            }
            distribution(r, logits, seen, q[j]);
            proposed.push_back(pick(q[j], uniform(random)));
            seen.push_back(proposed.back());
        }
        const int steps = (int) proposed.size() + 1;
        drafted += (long long) proposed.size();

        // one pass for every lane, the drafter was made with one sequence so it only reads the main lane's rows
        batch.clear();
        batch.add(id_last, n_past, 0, true);
        for (size_t j = 0; j < proposed.size(); j++) batch.add(proposed[j], (llama_pos) (n_past + 1 + j), 0, true);
        for (int lane = 0; lane < count; lane++) {
            batch.add(neg_last[lane], neg_past[lane], lane + 1, true);
            for (size_t j = 0; j < proposed.size(); j++) batch.add(proposed[j], (llama_pos) (neg_past[lane] + 1 + j), lane + 1, true);
        }
        if (llama_process(context, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
            s.exact = false;
            return finish(SampleEnd::Halted);
        }
        common_speculative_process(speculative, batch);

        // live scales can change as each token is handed over, so every position mixes with the scales of that moment
        std::vector<llama_token> emitted;
        for (int j = 0; j < steps; j++) {
            const float * with = llama_get_logits_ith(context, j);
            for (size_t i = 0; i < width; i++) mixed[low + i] = with[low + i];
            for (int lane = 0; lane < count; lane++) {
                const float g = (float) (lanes[lane].live ? *lanes[lane].live : lanes[lane].scale) - 1.0f;
                if (g == 0.0f) continue;
                const float * without = llama_get_logits_ith(context, (lane + 1) * steps + j);
                for (size_t i = 0; i < width; i++) mixed[low + i] += g * (with[low + i] - without[low + i]);
            }
            guided_distribution(r, with, mixed.data(), stage, p, scratch);
            llama_token token;
            bool        took = false;
            if (j == (int) proposed.size()) {
                token = pick(p, uniform(random));
            } else {
                const double target = probability(p, proposed[j]), draft = probability(q[j], proposed[j]);
                if (uniform(random) * draft < target) {
                    token = proposed[j];
                    took  = true;
                } else {
                    Distribution rest;
                    double       total = 0;
                    for (auto & choice : p) {
                        const double extra = choice.p - probability(q[j], choice.token);
                        if (extra > 0) {
                            rest.push_back({ choice.token, extra });
                            total += extra;
                        }
                    }
                    if (total <= 0) rest = p;
                    else
                        for (auto & choice : rest) choice.p /= total;
                    token = pick(rest, uniform(random));
                }
            }
            const bool stop = std::find(r.stops.begin(), r.stops.end(), token) != r.stops.end();
            if (stop || produced == r.limit) {
                result.stop_id = stop ? token : -1;
                s.exact        = false;
                return finish(stop ? SampleEnd::Stop : SampleEnd::Length);
            }
            emitted.push_back(token);
            stage.push_back(token);
            if (!on_token(token, piece(token))) halted = true;
            produced++;
            if (!took || halted) break;
            kept++;
        }

        const int held = (int) emitted.size() - 1;
        common_speculative_accept(speculative, 0, (uint16_t) held);
        prompt.push_back(id_last);
        for (int i = 0; i < held; i++) prompt.push_back(emitted[i]);
        n_past += 1 + held;
        llama_memory_seq_rm(llama_get_memory(context), 0, n_past, -1);
        llama_memory_seq_rm(llama_get_memory(draft_context), 0, n_past, -1);
        for (int lane = 0; lane < count; lane++) {
            s.decoded_neg[lane].push_back(neg_last[lane]);
            for (int i = 0; i < held; i++) s.decoded_neg[lane].push_back(emitted[i]);
            neg_past[lane] += 1 + held;
            llama_memory_seq_rm(llama_get_memory(context), lane + 1, neg_past[lane], -1);
            neg_last[lane] = emitted.back();
        }
        id_last = emitted.back();
    }
}

Lm::Lm() : d(new Impl) {}

Lm::~Lm() {
    unload();
    if (d->vocab_model) llama_model_free(d->vocab_model);
}

bool Lm::load(const LmOptions & opts, std::string * err) {
    d->opts = opts;
    llama_backend_init();
    llama_log_set(filtered_log, nullptr);
    if (!d->vocab_model) {
        llama_model_params vparams = llama_model_default_params();
        vparams.vocab_only         = true;
        d->vocab_model             = llama_model_load_from_file(opts.model.c_str(), vparams);
        if (!d->vocab_model) {
            if (err) *err = "cannot read the vocabulary of " + opts.model;
            return false;
        }
        d->vocab   = llama_model_get_vocab(d->vocab_model);
        d->n_vocab = llama_vocab_n_tokens(d->vocab);
        const int first = token_id("<|00000|>"), last = token_id("<|32767|>");
        if (first >= 0 && last == first + MUSIC_TOKENS - 1) d->music_first = first;
    }
    // the weights load on first use or when the owner prewarms
    d->spare_lanes  = LANES_PER_SLOT - 1;
    d->lane_context = opts.context;
    d->slots.assign(std::max(1, opts.slots), Slot());
    for (size_t i = 0; i < d->slots.size(); i++) {
        d->slots[i].base = (int) i * LANES_PER_SLOT;
        d->slots[i].decoded_neg.resize(LANES_PER_SLOT - 1);
    }
    return true;
}

bool Lm::loaded() const {
    return d->context != nullptr;
}

llama_model * Lm::model() const {
    return d->context ? d->model : nullptr;
}

const std::string & Lm::model_path() const {
    return d->opts.model;
}

bool Lm::ensure(std::string * err) {
    std::lock_guard<std::mutex> lock(d->load_mu);
    if (d->context) return true;
    if (d->opts.vocab_only) {
        if (err) *err = "this language model was opened for its vocabulary only";
        return false;
    }
    if (before_load) before_load(weight_bytes());
    const auto started = std::chrono::steady_clock::now();
    if (!d->load_weights(err)) {
        unload();
        return false;
    }
    fprintf(stderr, "[LM] loaded %s in %.1f s\n", d->opts.model.c_str(), seconds_since(started));
    return true;
}

void Lm::unload() {
    if (!d->context) return;
    if (d->speculative) common_speculative_free(d->speculative);
    d->speculative = nullptr;
    if (d->lora) llama_adapter_lora_free(d->lora);
    d->lora       = nullptr;
    d->lora_on    = false;
    d->lora_path.clear();
    d->lora_scale = 0.0f;
    d->blend.forget();
    d->drafter.reset();
    d->draft_context = nullptr;
    if (d->target) d->target.reset();
    else {
        llama_free(d->context);
        llama_model_free(d->model);
    }
    d->context = nullptr;
    d->model   = nullptr;
    if (d->markov.file) fclose(d->markov.file);
    d->markov = MarkovHead();
    d->reset_all();
    d->forget_openings();
    fprintf(stderr, "[LM] unloaded\n");
}

bool Lm::Impl::load_weights(std::string * err) {
    Impl *      d            = this;
    std::string drafter_path = opts.drafter;
    const int   n_slots      = (int) slots.size();
    if (!drafter_path.empty()) {
        gguf_context * meta = gguf_init_from_file(opts.model.c_str(), { true, nullptr });
        if (!meta) {
            if (err) *err = "cannot read " + opts.model;
            return false;
        }
        const auto  key     = gguf_find_key(meta, "qwen35.loop.ortho_epsilon");
        const bool  ortho   = key >= 0 && gguf_get_val_f32(meta, key) > 0;
        gguf_free(meta);
        const char * depth = std::getenv("ACEMUSIC_LOOP_DEPTH");
        gguf_context * draft = gguf_init_from_file(drafter_path.c_str(), { true, nullptr });
        if (!draft) {
            drafter_path.clear();
        } else {
            const std::string taps = std::string("ace.flash.draft_taps.") + (depth ? depth : "2");
            const bool ok = ortho ? gguf_find_key(draft, taps.c_str()) >= 0
                                  : ((!depth || std::strcmp(depth, "2") == 0) && gguf_find_key(draft, "ace.flash.draft_taps.2") < 0);
            gguf_free(draft);
            if (!ok) {
                fprintf(stderr, "[LM] drafter does not match this loop setup, sampling without it\n");
                drafter_path.clear();
            }
        }
    }
    llama_backend_init();
    llama_log_set(filtered_log, nullptr);
    int threads = opts.threads;
    d->n_batch  = std::max(64, opts.batch);
    // a shared decode can hold a prompt chunk from every song at once
    const int batch_cap = d->n_batch * n_slots + 64 * n_slots;
    if (threads < 0 && opts.gpu_layers != 0 && ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU)) threads = 1;
    if (!drafter_path.empty() && !opts.vocab_only) {
        common_params            params;
        std::vector<std::string> options = {
            "flash-lm", "-m", opts.model, "-md", drafter_path, "--spec-type", "draft-dspark", "--spec-draft-n-max", "8",
            "--no-spec-draft-backend-sampling", "-c", std::to_string(opts.context), "-b", std::to_string(batch_cap), "-ub", std::to_string(d->n_batch),
            "-ngl", std::to_string(opts.gpu_layers), "-ngld", std::to_string(opts.gpu_layers), "-sm", "none", "-mg", "0",
        };
        if (!opts.device.empty()) {
            for (const char * f : { "-dev", "-devd" }) {
                options.push_back(f);
                options.push_back(opts.device);
            }
        }
        std::vector<char *> words;
        for (auto & option : options) words.push_back(&option[0]);
        if (!common_params_parse((int) words.size(), words.data(), params, LLAMA_EXAMPLE_SPECULATIVE)) {
            if (err) *err = "bad llama params";
            return false;
        }
        if (threads > 0) {
            params.cpuparams.n_threads                         = threads;
            params.cpuparams_batch.n_threads                   = threads;
            params.speculative.draft.cpuparams.n_threads       = threads;
            params.speculative.draft.cpuparams_batch.n_threads = threads;
        }
        common_init();
        g_common_log = true;
        llama_log_set(filtered_log, nullptr);
        common_log_set_verbosity_thold(LOG_LEVEL_WARN);
        // four lanes per song (prompt, style, reference, earlier turn), with more songs they share one pool of the same size
        params.n_parallel = LANES_PER_SLOT * n_slots;
        params.n_ctx      = opts.context * LANES_PER_SLOT;
        params.kv_unified = n_slots > 1;
        d->target         = common_init_from_params(params);
        if (!d->target || !d->target->model() || !d->target->context()) {
            if (err) *err = "cannot load " + opts.model;
            return false;
        }
        params.n_parallel = 1;
        params.n_ctx      = opts.context;
        params.kv_unified = false;
        params.n_batch    = d->n_batch;
        d->model                         = d->target->model();
        d->context                       = d->target->context();
        common_params draft_params       = common_base_params_to_speculative(params);
        d->drafter                       = common_speculative_init_from_params(draft_params, d->model, d->context);
        if (!d->drafter || !d->drafter->model() || !d->drafter->context()) {
            if (err) *err = "cannot load the draft model " + drafter_path;
            return false;
        }
        params.speculative.draft.ctx_tgt = d->context;
        params.speculative.draft.ctx_dft = d->drafter->context();
        d->draft_context                 = d->drafter->context();
        d->speculative                   = common_speculative_init(params.speculative, 1);
    } else {
        llama_model_params mparams = llama_model_default_params();
        mparams.vocab_only         = opts.vocab_only;
        mparams.n_gpu_layers       = opts.gpu_layers;
        // a second visible gpu is for the audio decoder, keep every lm layer on the first
        mparams.split_mode         = LLAMA_SPLIT_MODE_NONE;
        mparams.main_gpu           = 0;
        static ggml_backend_dev_t devices[2] = {};
        devices[0] = opts.device.empty() ? nullptr : ggml_backend_dev_by_name(opts.device.c_str());
        if (devices[0]) mparams.devices = devices;
        d->model                   = llama_model_load_from_file(opts.model.c_str(), mparams);
        if (!d->model) {
            if (err) *err = "cannot load " + opts.model;
            return false;
        }
        if (!opts.vocab_only) {
            llama_context_params cparams = llama_context_default_params();
            cparams.n_ctx                = opts.context * LANES_PER_SLOT;
            cparams.n_seq_max            = LANES_PER_SLOT * n_slots;
            cparams.kv_unified           = n_slots > 1;
            cparams.n_batch              = batch_cap;
            cparams.n_ubatch             = d->n_batch;
            if (threads > 0) {
                cparams.n_threads       = threads;
                cparams.n_threads_batch = threads;
            }
            d->context = llama_init_from_model(d->model, cparams);
            if (!d->context) {
                if (err) *err = "cannot create the llama context";
                return false;
            }
        }
    }
    if (g_dropped_notices) fprintf(stderr, "[LM] filtered %llu vocabulary notices\n", g_dropped_notices);
    d->spare_lanes  = LANES_PER_SLOT - 1;
    d->lane_context = (int) llama_n_ctx(d->context) / LANES_PER_SLOT;
    d->drafter_path = d->speculative ? drafter_path : "";
    if (d->speculative) d->markov_open(drafter_path);
    d->reset_all();
    llama_set_loop_passes(d->context, d->passes);
    if (n_slots > 1) fprintf(stderr, "[LM] %d songs can sample together\n", n_slots);
    char desc[128];
    llama_model_desc(d->model, desc, sizeof(desc));
    const char * type = strrchr(desc, ' ');
    d->type           = type ? type + 1 : desc;
    return true;
}

static std::vector<int> tokenize_plain(const llama_vocab * vocab, const char * text, size_t size) {
    std::vector<llama_token> ids(size + 8);
    int count = llama_tokenize(vocab, text, (int) size, ids.data(), (int) ids.size(), false, true);
    if (count < 0) {
        ids.resize(-count);
        count = llama_tokenize(vocab, text, (int) size, ids.data(), (int) ids.size(), false, true);
    }
    return std::vector<int>(ids.begin(), ids.begin() + std::max(count, 0));
}

// llama looks for all 32768 music tokens in the whole text one by one, <|01234|> can be read straight off
std::vector<int> Lm::tokenize(const std::string & text) const {
    constexpr size_t SIZE = 9;
    auto music = [&](size_t at) {
        if (d->music_first < 0 || at + SIZE > text.size() || text.compare(at, 2, "<|") != 0 || text.compare(at + 7, 2, "|>") != 0) return -1;
        int value = 0;
        for (size_t i = at + 2; i < at + 7; i++) {
            if (text[i] < '0' || text[i] > '9') return -1;
            value = value * 10 + (text[i] - '0');
        }
        return value < MUSIC_TOKENS ? d->music_first + value : -1;
    };
    std::vector<int> out;
    size_t           from  = 0;
    auto             flush = [&](size_t to) {
        if (to == from) return;
        const std::vector<int> part = tokenize_plain(d->vocab, text.data() + from, to - from);
        out.insert(out.end(), part.begin(), part.end());
    };
    for (size_t at = text.find("<|"); at != std::string::npos;) {
        const int id = music(at);
        if (id < 0) {
            at = text.find("<|", at + 1);
            continue;
        }
        flush(at);
        out.push_back(id);
        from = at + SIZE;
        at   = text.find("<|", from);
    }
    flush(text.size());
    return out;
}

std::string Lm::detokenize(const std::vector<int> & ids) const {
    if (ids.empty()) return "";
    std::vector<llama_token> tokens(ids.begin(), ids.end());
    std::string              text(tokens.size() * 16 + 64, '\0');
    int count = llama_detokenize(d->vocab, tokens.data(), (int) tokens.size(), &text[0], (int) text.size(), false, true);
    if (count < 0) {
        text.resize(-count);
        count = llama_detokenize(d->vocab, tokens.data(), (int) tokens.size(), &text[0], (int) text.size(), false, true);
    }
    text.resize(std::max(count, 0));
    return text;
}

int Lm::token_id(const std::string & token) const {
    std::vector<int> ids = tokenize(token);
    return ids.size() == 1 ? ids[0] : -1;
}

int Lm::n_vocab() const {
    return d->n_vocab;
}

std::string Lm::weight_type() const {
    return d->type;
}

bool Lm::has_drafter() const {
    return !d->drafter_path.empty();
}

int Lm::guide_lanes() const {
    return d->spare_lanes;
}

int Lm::context() const {
    return d->lane_context;
}

int Lm::slots() const {
    return (int) d->slots.size();
}

int Lm::take_slot() {
    std::unique_lock<std::mutex> lock(d->slot_mu);
    for (;;) {
        for (size_t i = 0; i < d->slots.size(); i++) {
            if (!d->slots[i].taken) {
                d->slots[i].taken = true;
                return (int) i;
            }
        }
        d->slot_cv.wait(lock);
    }
}

void Lm::give_slot(int slot) {
    {
        std::lock_guard<std::mutex> lock(d->slot_mu);
        if (slot >= 0 && slot < (int) d->slots.size()) d->slots[slot].taken = false;
    }
    d->slot_cv.notify_all();
}

size_t Lm::weight_bytes() const {
    std::error_code ec;
    const size_t    ctx   = (size_t) d->opts.context;
    // fitted to what a 3080 really held mid song at 4k and 24k context, the drafter brings its own kv and buffers
    size_t bytes = (size_t) std::filesystem::file_size(d->opts.model, ec) + ((size_t) 1100 << 20) + ctx * 84 * 1024 + (d->slots.size() - 1) * ((size_t) 220 << 20);
    if (!d->opts.drafter.empty()) bytes += (size_t) std::filesystem::file_size(d->opts.drafter, ec) + ((size_t) 150 << 20) + ctx * 42 * 1024;
    return bytes;
}

bool Lm::on_gpu() const {
    return d->opts.gpu_layers != 0;
}

long long Lm::hidden_cells() {
    const long long total = llama_hide_span_cells(), fresh = total - d->hide_cells;
    d->hide_cells         = total;
    return fresh;
}

bool Lm::use_passes(float passes, std::string * err) {
    if (passes == d->passes) return true;
    d->passes = passes;
    if (!ensure(err)) return false;
    std::lock_guard<std::mutex> hold(d->ctx_mu);
    llama_synchronize(d->context);
    llama_set_loop_passes(d->context, passes);
    for (Slot & slot : d->slots) slot.exact = false;
    d->forget_openings();
    return true;
}

bool Lm::use_lora(const std::string & path, float scale, std::string * err) {
    const bool off = path.empty() || scale == 0.0f;
    if (off && !d->lora_on) return true;
    if (!off && d->lora_on && path == d->lora_path && scale == d->lora_scale) return true;
    if (!ensure(err)) return false;
    auto settle = [&]() {
        d->lora_on    = !off;
        d->lora_scale = off ? 0.0f : scale;
        for (Slot & slot : d->slots) slot.exact = false;
        d->forget_openings();
        fprintf(stderr, "[LM] lora %s\n", off ? "off" : (path + " at " + std::to_string(scale)).c_str());
    };
    if (!off && d->opts.blend && std::filesystem::path(path).extension() != ".gguf") {
        try {
            const std::vector<LoraWeight> weights = read_lora(d->model, path);
            std::string                   why;
            std::lock_guard<std::mutex>   hold(d->ctx_mu);
            llama_synchronize(d->context);
            if (d->blend.apply(d->model, d->opts.model, weights, scale, &why)) {
                llama_set_adapters_lora(d->context, nullptr, 0, nullptr);
                if (d->lora) llama_adapter_lora_free(d->lora);
                d->lora      = nullptr;
                d->lora_path = path;
                settle();
                return true;
            }
            fprintf(stderr, "[LM] not blending the lora, it runs next to the weights: %s\n", why.c_str());
        } catch (const std::exception & e) {
            if (err) *err = e.what();
            return false;
        }
    }
    if (d->blend.active()) {
        bool clean;
        {
            std::lock_guard<std::mutex> hold(d->ctx_mu);
            llama_synchronize(d->context);
            clean = d->blend.restore(d->model, d->opts.model, err);
        }
        d->lora_on = false;
        if (!clean) {
            unload();
            return false;
        }
    }
    llama_adapter_lora * next = d->lora;
    if (!off && (path != d->lora_path || !d->lora)) {
        next = load_lora(d->model, path, err);
        if (!next) return false;
    }
    float s  = scale;
    int   rc;
    {
        std::lock_guard<std::mutex> hold(d->ctx_mu);
        rc = off ? llama_set_adapters_lora(d->context, nullptr, 0, nullptr) : llama_set_adapters_lora(d->context, &next, 1, &s);
    }
    if (rc != 0) {
        if (next != d->lora) llama_adapter_lora_free(next);
        if (err) *err = "the language model would not take the lora";
        return false;
    }
    // one adapter stays loaded at a time so a small card does not fill up
    if (next != d->lora) {
        if (d->lora) llama_adapter_lora_free(d->lora);
        d->lora      = next;
        d->lora_path = path;
    }
    settle();
    return true;
}

void Lm::hide_reference(const ReferenceHide & h, int slot) {
    Slot & s = d->slots[std::clamp(slot, 0, (int) d->slots.size() - 1)];
    // only music tokens written under another width are stale, the prompt never is
    if (h.expected > 0 && h.frames != s.hide_width) {
        s.exact      = false;
        s.hide_width = h.frames;
    }
    s.hide = h;
}

std::vector<float> Lm::score(const std::vector<int> & ids, size_t from, int first, int last, const CancelFn & cancelled) {
    std::vector<float> out;
    std::string        err;
    if (!ensure(&err)) throw std::runtime_error(err);
    if (first < 0) first = 0, last = d->n_vocab - 1;
    if (from == 0 || from >= ids.size() || last < first || last >= d->n_vocab) return out;
    std::lock_guard<std::mutex> hold(d->ctx_mu);
    llama_memory_clear(llama_get_memory(d->context), true);
    d->reset_all();
    d->draft_stale = d->speculative != nullptr;
    llama_hide_span_set(0, 0, 0, 0, 0.0f, 0);
    // each range change re plans llama's buffers, so dont flip it back and forth per call
    const bool whole = first == 0 && last == d->n_vocab - 1;
    llama_set_output_range(d->context, whole ? 0 : first, whole ? 0 : last - first + 1);
    out.reserve(ids.size() - from);
    bool ok = true;
    for (size_t start = 0; start < ids.size() && ok; start += d->n_batch) {
        if (cancelled && cancelled()) {
            ok = false;
            break;
        }
        const size_t count = std::min(ids.size() - start, (size_t) d->n_batch);
        llama_batch  batch = llama_batch_init((int) count, 0, 1);
        std::vector<size_t> wanted;
        for (size_t i = 0; i < count; i++) {
            const size_t pos   = start + i;
            const bool   keep  = pos + 1 >= from && pos + 1 < ids.size();
            batch.token[i]     = ids[pos];
            batch.pos[i]       = (llama_pos) pos;
            batch.n_seq_id[i]  = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i]    = keep;
            if (keep) wanted.push_back(i);
        }
        batch.n_tokens = (int) count;
        ok             = llama_decode(d->context, batch) == 0;
        llama_batch_free(batch);
        if (!ok || wanted.empty()) continue;
        std::vector<const float *> rows(wanted.size());
        for (size_t k = 0; k < wanted.size(); k++) rows[k] = llama_get_logits_ith(d->context, (int32_t) wanted[k]);
        const size_t base = out.size();
        out.resize(base + wanted.size());
        auto work = [&](size_t a, size_t b) {
            for (size_t k = a; k < b; k++) {
                const float * row  = rows[k];
                const int     next = ids[start + wanted[k] + 1];
                float         top  = row[first];
                for (int id = first + 1; id <= last; id++) top = std::max(top, row[id]);
                float sum = 0;
                for (int id = first; id <= last; id++) sum += std::exp(row[id] - top);
                out[base + k] = next >= first && next <= last ? row[next] - top - std::log(sum) : -1e9f;
            }
        };
        const size_t n = std::clamp<size_t>(wanted.size() / 16, 1, std::max(1u, std::thread::hardware_concurrency()));
        std::vector<std::thread> pool;
        for (size_t t = 1; t < n; t++) pool.emplace_back(work, wanted.size() * t / n, wanted.size() * (t + 1) / n);
        work(0, wanted.size() / n);
        for (auto & th : pool) th.join();
    }
    llama_memory_clear(llama_get_memory(d->context), true);
    if (!ok) out.clear();
    return out;
}

SampleResult Lm::sample(const Recipe & r, const std::vector<int> & ids_in, const TokenFn & on_token, const CancelFn & cancelled, const std::vector<Lane> & lanes_in, int slot) {
    std::vector<llama_token> ids(ids_in.begin(), ids_in.end());
    std::string              err;
    if (!ensure(&err)) throw std::runtime_error(err);
    Slot & s = d->slots[std::clamp(slot, 0, (int) d->slots.size() - 1)];
    // the drafter holds one sequence, so it only runs for the first slot while no other song is taking a turn
    bool alone = s.base == 0;
    {
        std::lock_guard<std::mutex> lock(d->slot_mu);
        for (const Slot & other : d->slots) alone = alone && (&other == &s || !other.taken);
    }
    const bool draft = d->speculative && r.draft > 0 && alone;
    struct Active {
        Impl * d;
        bool   on;
        Active(Impl * impl, bool counted) : d(impl), on(counted) {
            if (!on) return;
            std::lock_guard<std::mutex> lock(d->batch_mu);
            d->active++;
        }
        ~Active() {
            if (!on) return;
            {
                std::lock_guard<std::mutex> lock(d->batch_mu);
                d->active--;
            }
            d->batch_cv.notify_all();
        }
    } active(d.get(), !draft);
    s.batched = !draft;
    try {
        std::vector<Lane> lanes(lanes_in.begin(), lanes_in.begin() + std::min((int) lanes_in.size(), d->spare_lanes));
        if (!draft && s.base == 0) d->draft_stale = d->speculative != nullptr;
        if (!lanes.empty()) return draft ? d->sample_speculative_guided(s, r, ids, lanes, on_token, cancelled) : d->sample_guided(s, r, ids, lanes, on_token, cancelled);
        return draft ? d->sample_speculative(s, r, ids, on_token, cancelled) : d->sample_plain(s, r, ids, on_token, cancelled);
    } catch (...) {
        // a callback threw mid stage, the memory no longer matches what we think it holds
        s.exact = false;
        throw;
    }
}

}  // namespace flash
