#include "flash/audiotok.h"

#include "llama.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>

namespace flash {

namespace {

constexpr int MUSIC_TOKENS = 32768;
constexpr int WINDOW       = 5000;
constexpr int STRIDE       = 4000;
constexpr int CONTEXT      = 16384;
constexpr int MAX_TEXT     = 2500;

const char * SYSTEM = "# Instruction\nGenerate audio semantic tokens based on the given conditions:";

void set_depth(const char * value) {
#ifdef _WIN32
    _putenv_s("ACEMUSIC_LOOP_DEPTH", value ? value : "");
#else
    if (value) setenv("ACEMUSIC_LOOP_DEPTH", value, 1);
    else unsetenv("ACEMUSIC_LOOP_DEPTH");
#endif
}

}  // namespace

struct AudioTok::Impl {
    std::string           path, device;
    int                   gpu_layers = 999, threads = -1, n_batch = 512;
    llama_model *         model   = nullptr;
    llama_context *       context = nullptr;
    const llama_vocab *   vocab   = nullptr;
    int                   first = -1, n_embd = 0;
    bool                  keep = false;

    ~Impl() { unload(); }

    void unload() {
        if (context) llama_free(context);
        if (model) llama_model_free(model);
        context = nullptr;
        model   = nullptr;
        vocab   = nullptr;
    }

    std::vector<llama_token> tokenize(const std::string & text) const {
        std::vector<llama_token> ids(text.size() + 8);
        int count = llama_tokenize(vocab, text.data(), (int) text.size(), ids.data(), (int) ids.size(), false, true);
        if (count < 0) {
            ids.resize(-count);
            count = llama_tokenize(vocab, text.data(), (int) text.size(), ids.data(), (int) ids.size(), false, true);
        }
        ids.resize(std::max(0, count));
        return ids;
    }

    bool load(std::string * err) {
        if (context) return true;
        // trained with two visits of the core, whatever the main lm runs at
        const char * before = std::getenv("ACEMUSIC_LOOP_DEPTH");
        const std::string saved = before ? before : "";
        set_depth("2");
        llama_model_params mparams = llama_model_default_params();
        mparams.n_gpu_layers       = gpu_layers;
        mparams.split_mode         = LLAMA_SPLIT_MODE_NONE;
        mparams.main_gpu           = 0;
        static ggml_backend_dev_t devices[2] = {};
        devices[0] = device.empty() ? nullptr : ggml_backend_dev_by_name(device.c_str());
        if (devices[0]) mparams.devices = devices;
        model                      = llama_model_load_from_file(path.c_str(), mparams);
        set_depth(before ? saved.c_str() : nullptr);
        if (!model) {
            if (err) *err = "cannot load " + path;
            return false;
        }
        vocab  = llama_model_get_vocab(model);
        n_embd = llama_model_n_embd_inp(model);
        const auto zero = tokenize("<|00000|>"), last = tokenize("<|32767|>");
        if (zero.size() != 1 || last.size() != 1 || last[0] != zero[0] + MUSIC_TOKENS - 1) {
            if (err) *err = "the audio tokenizer lm has no music tokens";
            return false;
        }
        first = zero[0];
        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx                = CONTEXT;
        cparams.n_seq_max            = 1;
        cparams.n_batch              = n_batch;
        cparams.n_ubatch             = n_batch;
        const int t = threads < 0 && gpu_layers != 0 ? 1 : threads;
        if (t > 0) {
            cparams.n_threads       = t;
            cparams.n_threads_batch = t;
        }
        context = llama_init_from_model(model, cparams);
        if (!context) {
            if (err) *err = "cannot create the audio tokenizer context";
            return false;
        }
        llama_set_output_range(context, first, MUSIC_TOKENS);
        return true;
    }

    bool decode_tokens(const std::vector<llama_token> & ids, int & pos) {
        for (size_t start = 0; start < ids.size(); start += n_batch) {
            const int   count = (int) std::min(ids.size() - start, (size_t) n_batch);
            llama_batch batch = llama_batch_init(count, 0, 1);
            for (int i = 0; i < count; i++) {
                batch.token[i]     = ids[start + i];
                batch.pos[i]       = pos++;
                batch.n_seq_id[i]  = 1;
                batch.seq_id[i][0] = 0;
                batch.logits[i]    = false;
            }
            batch.n_tokens = count;
            const int rc   = llama_decode(context, batch);
            llama_batch_free(batch);
            if (rc != 0) return false;
        }
        return true;
    }

    // rows [n, n_embd], with outputs it hands every row's best music token to pick
    template <typename Pick> bool decode_rows(const float * rows, const float * slot, int n, int & pos, Pick pick) {
        for (int start = 0; start < n; start += n_batch) {
            const int   count = std::min(n - start, n_batch);
            llama_batch batch = llama_batch_init(count, n_embd, 1);
            // embedding rows carry every m-rope section, laid out section major, text rows are [p, p, p, 0]
            std::vector<llama_pos> sections((size_t) count * 4, 0);
            for (int i = 0; i < count; i++) {
                const float * src = rows + (size_t) (start + i) * n_embd;
                float *       dst = batch.embd + (size_t) i * n_embd;
                for (int c = 0; c < n_embd; c++) dst[c] = slot ? src[c] + slot[c] : src[c];
                for (int j = 0; j < 3; j++) sections[(size_t) j * count + i] = pos;
                pos++;
                batch.n_seq_id[i]  = 1;
                batch.seq_id[i][0] = 0;
                batch.logits[i]    = slot != nullptr;
            }
            llama_pos * own = batch.pos;
            batch.pos       = sections.data();
            batch.n_tokens  = count;
            const int rc    = llama_decode(context, batch);
            batch.pos       = own;
            llama_batch_free(batch);
            if (rc != 0) return false;
            if (slot) {
                for (int i = 0; i < count; i++) {
                    const float * logits = llama_get_logits_ith(context, i) + first;
                    pick(start + i, (int) (std::max_element(logits, logits + MUSIC_TOKENS) - logits));
                }
            }
        }
        return true;
    }
};

AudioTok::AudioTok() : d(new Impl) {}

AudioTok::~AudioTok() = default;

void AudioTok::configure(const std::string & lm, int gpu_layers, int threads, bool keep, const std::string & device) {
    d->device     = device;
    d->path       = lm;
    d->gpu_layers = gpu_layers;
    d->threads    = threads;
    d->keep       = keep;
}

bool AudioTok::available() const {
    return !d->path.empty() && std::filesystem::exists(d->path);
}

std::string AudioTok::version() const {
    std::error_code ec;
    if (!available()) return "";
    const auto size = std::filesystem::file_size(d->path, ec);
    const auto when = std::filesystem::last_write_time(d->path, ec).time_since_epoch().count();
    return std::to_string(size) + "-" + std::to_string(when);
}

int AudioTok::width() {
    std::lock_guard<std::mutex> lock(busy);
    std::string                 err;
    return d->load(&err) ? d->n_embd : 0;
}

std::vector<int> AudioTok::run(const std::vector<float> & rows, const std::vector<float> & slot, const std::string & caption, const std::string & lyrics, std::string * err) {
    std::lock_guard<std::mutex> lock(busy);
    // gives the card back to the render that comes right after
    std::vector<int> codes = d->load(err) ? run_loaded(rows, slot, caption, lyrics, err) : std::vector<int>{};
    if (!d->keep) d->unload();
    return codes;
}

std::vector<int> AudioTok::run_loaded(const std::vector<float> & rows, const std::vector<float> & slot, const std::string & caption, const std::string & lyrics, std::string * err) {
    const auto started = std::chrono::steady_clock::now();
    const int  frames  = (int) (rows.size() / d->n_embd);
    if (frames < 1 || (int) slot.size() != d->n_embd) {
        if (err) *err = "the audio rows do not match the tokenizer lm";
        return {};
    }
    auto head = [&](bool words) {
        std::string body;
        if (!caption.empty()) body += "# Caption\n" + caption + "\n";
        if (words && !lyrics.empty()) body += (body.empty() ? "" : "\n") + std::string("# Lyric\n") + lyrics + "\n";
        body += (body.empty() ? "" : "\n") + std::string("# Audio\n");
        return d->tokenize(std::string("<|im_start|>system\n") + SYSTEM + "<|im_end|>\n<|im_start|>user\n" + body);
    };
    std::vector<llama_token> ids_a = head(true);
    // very long lyrics would push the audio past the context, the sound matters more
    if ((int) ids_a.size() > MAX_TEXT) ids_a = head(false);
    const std::vector<llama_token> ids_b = d->tokenize("<|im_end|>\n<|im_start|>assistant\n\n");
    std::vector<int> codes(frames, 0), score(frames, -1);
    std::vector<int> starts;
    for (int s = 0; s < std::max(1, frames - WINDOW); s += STRIDE) starts.push_back(s);
    if (frames > WINDOW) starts.push_back(frames - WINDOW);
    for (int s : starts) {
        const int     n    = std::min(WINDOW, frames - s);
        const float * part = rows.data() + (size_t) s * d->n_embd;
        llama_memory_clear(llama_get_memory(d->context), true);
        int  pos = 0;
        bool ok  = d->decode_tokens(ids_a, pos) && d->decode_rows(part, nullptr, n, pos, [](int, int) {}) && d->decode_tokens(ids_b, pos) &&
                  d->decode_rows(part, slot.data(), n, pos, [&](int j, int code) {
                      // each frame comes from the window where it sits furthest from an edge
                      const int edge = std::min(j + 1, n - j);
                      if (edge > score[s + j]) {
                          score[s + j] = edge;
                          codes[s + j] = code;
                      }
                  });
        if (!ok) {
            if (err) *err = "the audio tokenizer lm failed to decode";
            return {};
        }
    }
    llama_memory_clear(llama_get_memory(d->context), true);
    fprintf(stderr, "[audiotok] %d frames in %zu windows, %zu prompt tokens, %.1f s\n", frames, starts.size(), ids_a.size() + ids_b.size(),
            std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count());
    return codes;
}

}  // namespace flash
