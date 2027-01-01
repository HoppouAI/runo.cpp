// qwen3 asr language model, writes the words of several audio pieces at once
#pragma once

#include "ggml-backend.h"
#include "llama.h"

#include <algorithm>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace runo::words {

struct Written {
    std::string language, text;
    bool        looped = false;
};

class Pen {
  public:
    static constexpr int kSeats = 8, kRoom = 1280, kLongest = 640, kBatch = 2048;

    Pen(const std::string & path, const std::string & device) {
        llama_model_params mp = llama_model_default_params();
        ggml_backend_dev_t dev = device.empty() || device == "CPU" ? nullptr : ggml_backend_dev_by_name(device.c_str());
        ggml_backend_dev_t devices[2] = { dev, nullptr };
        mp.n_gpu_layers = dev ? 999 : 0;
        mp.split_mode   = LLAMA_SPLIT_MODE_NONE;
        if (dev) mp.devices = devices;
        model = llama_model_load_from_file(path.c_str(), mp);
        if (!model) throw std::runtime_error("cannot load " + path);
        vocab = llama_model_get_vocab(model);
        width = llama_model_n_embd_inp(model);
        const auto tag = tokens("<asr_text>");
        if (tag.size() != 1) {
            close();
            throw std::runtime_error("that is not a qwen3 asr model");
        }
        text_tag = tag[0];
    }
    ~Pen() { close(); }
    Pen(const Pen &)             = delete;
    Pen & operator=(const Pen &) = delete;

    int    size() const { return width; }
    size_t bytes() const { return llama_model_size(model) + (context ? kv(seats) : 0); }
    // what the cache of this many seats takes
    static size_t kv(int seats) { return (size_t) seats * kRoom * 28 * 2 * 1024 * 2; }

    // one row list per piece, at most kSeats of them
    std::vector<Written> write(const std::vector<const std::vector<float> *> & pieces, const std::string & language, const std::string & hint, const std::function<void()> & step) {
        const int count = (int) pieces.size();
        open(count);
        llama_memory_clear(llama_get_memory(context), true);
        auto head = tokens("<|im_start|>system\n" + clean(hint) + "<|im_end|>\n<|im_start|>user\n<|audio_start|>");
        if (head.size() > 256) head = tokens("<|im_start|>system\n<|im_end|>\n<|im_start|>user\n<|audio_start|>");
        const auto tail = tokens("<|audio_end|><|im_end|>\n<|im_start|>assistant\n" + (language.empty() ? "" : "language " + clean(language) + "<asr_text>"));
        std::vector<Seat> seat(count);
        Batch             batch(kBatch, width);
        for (int s = 0; s < count; s++) {
            for (llama_token t : head) batch.token(t, seat[s].at++, s, false);
            seat[s].wrote = !language.empty();
            seat[s].said.language = language;
        }
        run(batch);
        step();
        for (int s = 0; s < count; s++) {
            const int rows = (int) (pieces[s]->size() / width);
            for (int r = 0; r < rows; r++) {
                if (batch.full()) run(batch);
                batch.row(pieces[s]->data() + (size_t) r * width, seat[s].at++, s);
            }
        }
        run(batch);
        step();
        for (int s = 0; s < count; s++) {
            for (size_t i = 0; i < tail.size(); i++) batch.token(tail[i], seat[s].at++, s, i + 1 == tail.size());
            seat[s].from = batch.size() - 1;
        }
        for (int n = 0; batch.size() > 0; n++) {
            run(batch);
            if (n % 8 == 0) step();
            for (int s = 0; s < count; s++) {
                Seat & me = seat[s];
                if (me.over) continue;
                const llama_token t = pick(me.from);
                if (llama_vocab_is_eog(vocab, t) || me.at + 1 >= kRoom || n >= kLongest) {
                    me.over = true;
                    continue;
                }
                if (t == text_tag && !me.wrote) {
                    me.wrote         = true;
                    me.said.language = spoken(words(me.ids));
                    me.ids.clear();
                } else {
                    me.ids.push_back(t);
                    if (me.wrote && loops(me.ids)) {
                        me.said.looped = me.over = true;
                        continue;
                    }
                }
                batch.token(t, me.at++, s, true);
                me.from = batch.size() - 1;
            }
        }
        std::vector<Written> out;
        for (Seat & s : seat) {
            s.said.text = trim(words(s.ids));
            out.push_back(std::move(s.said));
        }
        return out;
    }

  private:
    struct Seat {
        llama_pos                at    = 0;
        int                      from  = 0;
        bool                     wrote = false, over = false;
        std::vector<llama_token> ids;
        Written                  said;
    };

    // tokens or audio rows, never both before the next run
    class Batch {
      public:
        Batch(int room, int width) : room(room), width(width), ids(room), where((size_t) room * 4), pos(room), seats(room), n_seats(room, 1), seat_ptr(room), want(room) {
            for (int i = 0; i < room; i++) seat_ptr[i] = &seats[i];
        }
        int  size() const { return n; }
        bool full() const { return n == room; }
        void token(llama_token id, llama_pos at, int seat, bool output) {
            if (full()) throw std::runtime_error("the prompt is too long");
            audio  = false;
            ids[n] = id;
            put(at, seat, output);
        }
        void row(const float * data, llama_pos at, int seat) {
            if (rows.empty()) rows.resize((size_t) room * width);
            audio = true;
            std::copy(data, data + width, rows.begin() + (size_t) n * width);
            put(at, seat, false);
        }
        llama_batch view() {
            llama_batch b = {};
            b.n_tokens    = n;
            b.token       = audio ? nullptr : ids.data();
            b.embd        = audio ? rows.data() : nullptr;
            b.n_seq_id    = n_seats.data();
            b.seq_id      = seat_ptr.data();
            b.logits      = want.data();
            b.pos         = pos.data();
            if (audio) {
                // embedding rows carry every m-rope section, text like rows are [p, p, p, 0]
                std::fill(where.begin(), where.end(), 0);
                for (int j = 0; j < 3; j++) std::copy(pos.begin(), pos.begin() + n, where.begin() + (size_t) j * n);
                b.pos = where.data();
            }
            return b;
        }
        void clear() { n = 0; }

      private:
        int                         room, width, n = 0;
        bool                        audio = false;
        std::vector<llama_token>    ids;
        std::vector<float>          rows;
        std::vector<llama_pos>      where, pos;
        std::vector<llama_seq_id>   seats;
        std::vector<int32_t>        n_seats;
        std::vector<llama_seq_id *> seat_ptr;
        std::vector<int8_t>         want;

        void put(llama_pos at, int seat, bool output) {
            pos[n]   = at;
            seats[n] = seat;
            want[n]  = output;
            n++;
        }
    };

    llama_model *                model   = nullptr;
    llama_context *              context = nullptr;
    const llama_vocab *          vocab   = nullptr;
    std::vector<llama_sampler *> pickers;
    int                          width = 0, seats = 0;
    llama_token                  text_tag = 0;

    void shut() {
        if (context) llama_free(context);
        for (llama_sampler * s : pickers) llama_sampler_free(s);
        context = nullptr;
        pickers.clear();
        seats = 0;
    }
    void close() {
        shut();
        if (model) llama_model_free(model);
        model = nullptr;
    }
    void open(int count) {
        if (context && seats >= count) return;
        shut();
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx      = (uint32_t) (count * kRoom);
        cp.n_seq_max  = (uint32_t) count;
        cp.n_batch    = kBatch;
        cp.n_ubatch   = 1024;
        cp.kv_unified = false;
        // the best word is picked on the card, the whole vocabulary never travels
        std::vector<llama_sampler_seq_config> chains;
        for (int s = 0; s < count; s++) {
            llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
            llama_sampler_chain_add(chain, llama_sampler_init_greedy());
            pickers.push_back(chain);
            chains.push_back({ s, chain });
        }
        cp.samplers   = chains.data();
        cp.n_samplers = chains.size();
        context       = llama_init_from_model(model, cp);
        if (!context) {
            shut();
            throw std::runtime_error("out of memory for the words model");
        }
        seats = count;
    }

    void run(Batch & batch) {
        if (!batch.size()) return;
        const int rc = llama_decode(context, batch.view());
        batch.clear();
        if (rc != 0) throw std::runtime_error("the words model failed to run");
    }
    llama_token pick(int i) const {
        const llama_token t = llama_get_sampled_token_ith(context, i);
        if (t != LLAMA_TOKEN_NULL) return t;
        const float * row = llama_get_logits_ith(context, i);
        if (!row) throw std::runtime_error("the words model gave no answer");
        return (llama_token) (std::max_element(row, row + llama_vocab_n_tokens(vocab)) - row);
    }

    std::vector<llama_token> tokens(const std::string & text) const {
        std::vector<llama_token> ids(text.size() + 8);
        const int                n = llama_tokenize(vocab, text.data(), (int) text.size(), ids.data(), (int) ids.size(), false, true);
        ids.resize((size_t) std::max(0, n));
        return ids;
    }
    std::string words(const std::vector<llama_token> & ids) const {
        std::string out;
        char        buf[256];
        for (llama_token t : ids) {
            const int n = llama_token_to_piece(vocab, t, buf, sizeof(buf), 0, false);
            if (n > 0) out.append(buf, (size_t) n);
        }
        return out;
    }

    static std::string clean(std::string s) {
        for (size_t at; (at = s.find("<|")) != std::string::npos;) s.erase(at, 2);
        return s;
    }
    static std::string trim(const std::string & s) {
        const size_t a = s.find_first_not_of(" \r\n\t"), b = s.find_last_not_of(" \r\n\t");
        return a == std::string::npos ? "" : s.substr(a, b - a + 1);
    }
    static std::string spoken(const std::string & said) {
        const size_t at   = said.find("language ");
        std::string  name = at == std::string::npos ? "" : trim(said.substr(at + 9));
        return name == "None" ? "" : name;
    }

    // choruses repeat for real, so only many rounds of the same few words count, all but four of them are dropped
    static bool loops(std::vector<llama_token> & ids) {
        for (size_t n = 1; n <= 40; n++) {
            const size_t rounds = n == 1 ? 16 : n <= 4 ? 10 : n <= 10 ? 7 : 5;
            if (ids.size() < n * rounds) break;
            bool same = true;
            for (size_t i = ids.size() - n * (rounds - 1); i < ids.size() && same; i++) same = ids[i] == ids[i - n];
            if (!same) continue;
            ids.resize(ids.size() - n * (rounds - 4));
            return true;
        }
        return false;
    }
};

}  // namespace runo::words
