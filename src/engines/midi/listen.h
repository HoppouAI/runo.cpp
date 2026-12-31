// the model that hears notes: 8 s windows every 2 s, what they say about a frame gets averaged
#pragma once

#include "spectrum.h"

#include <functional>
#include <future>
#include <memory>

namespace runo::midi {

constexpr double kFrame    = 0.02;
constexpr int    kChannels = 368, kHeads = 6;

enum Map { kOnset, kHeld, kOffset, kOnset2, kHeld2, kOffset2 };

using Step = std::function<void(double)>;

struct Heard {
    int start = 0, end = 0, key = 0;
};

// what the model thought at every frame and key, on the card when it fits
class Thoughts {
  public:
    Thoughts(hsvc::Device & dev, int frames, bool on_card) : dev_(dev), frames_(frames) {
        if (on_card) {
            ctx_    = ggml_init({ ggml_tensor_overhead() * 2, nullptr, true });
            card_   = ggml_new_tensor_2d(ctx_, GGML_TYPE_F16, (int64_t) kChannels * kKeys, frames);
            buffer_ = ggml_backend_alloc_ctx_tensors(ctx_, dev.gpu);
            if (buffer_) ggml_backend_buffer_clear(buffer_, 0);
        }
        if (!buffer_) memory_.resize((size_t) frames * kKeys * kChannels);
    }

    ~Thoughts() {
        if (buffer_) ggml_backend_buffer_free(buffer_);
        if (ctx_) ggml_free(ctx_);
    }

    Thoughts(const Thoughts &)             = delete;
    Thoughts & operator=(const Thoughts &) = delete;

    // some finished frames, `from` is where they start in the recording and can lie before it
    void add(ggml_tensor * done, int from) {
        const int    have = (int) done->ne[3], a = std::max(0, from), b = std::min(frames_, from + have);
        const size_t row  = (size_t) kChannels * kKeys * sizeof(ggml_fp16_t);
        if (b <= a) return;
        if (!buffer_) {
            ggml_backend_tensor_get(done, memory_.data() + (size_t) a * kKeys * kChannels, (size_t) (a - from) * row, (size_t) (b - a) * row);
            return;
        }
        ggml_context * c = ggml_init({ ggml_tensor_overhead() * 4, nullptr, true });
        ggml_tensor *  s = ggml_view_2d(c, done, (int64_t) kChannels * kKeys, b - a, row, (size_t) (a - from) * row);
        ggml_tensor *  d = ggml_view_2d(c, card_, (int64_t) kChannels * kKeys, b - a, row, (size_t) a * row);
        ggml_backend_view_init(s);
        ggml_backend_view_init(d);
        ggml_backend_tensor_copy(s, d);
        ggml_free(c);
    }

    // the mean over each stretch of frames on its key, [stretches][channels]
    std::vector<float> means(const std::vector<Heard> & over) const {
        std::vector<float>   out(over.size() * kChannels, 0.0f);
        std::vector<int32_t> rows;
        std::vector<int>     owner;
        for (size_t i = 0; i < over.size(); i++)
            for (int t = over[i].start; t < over[i].end; t++) {
                rows.push_back(t * kKeys + over[i].key);
                owner.push_back((int) i);
            }
        if (!buffer_) {
            hsvc::parallel_for((int) over.size(), [&](int i0, int i1) {
                std::vector<float> one(kChannels);
                for (int i = i0; i < i1; i++)
                    for (int t = over[i].start; t < over[i].end; t++) {
                        ggml_fp16_to_fp32_row(memory_.data() + ((size_t) t * kKeys + over[i].key) * kChannels, one.data(), kChannels);
                        for (int c = 0; c < kChannels; c++) out[(size_t) i * kChannels + c] += one[c];
                    }
            }, 16);
        } else if (!rows.empty()) {
            const int            chunk = 32768;
            Plan                 p(dev_, 16);
            ggml_tensor *        want = p.input(GGML_TYPE_I32, chunk);
            ggml_tensor *        got  = p.output(ggml_get_rows(p.ctx, ggml_reshape_2d(p.ctx, card_, kChannels, (int64_t) kKeys * frames_), want));
            std::vector<float>   back((size_t) chunk * kChannels);
            std::vector<int32_t> ask(chunk);
            p.ready();
            for (size_t at = 0; at < rows.size(); at += chunk) {
                const size_t n = std::min<size_t>(chunk, rows.size() - at);
                std::fill(ask.begin(), ask.end(), 0);
                std::copy_n(rows.begin() + at, n, ask.begin());
                send(want, ask.data());
                p.run();
                ggml_backend_tensor_get(got, back.data(), 0, n * kChannels * sizeof(float));
                for (size_t i = 0; i < n; i++) {
                    float * o = out.data() + (size_t) owner[at + i] * kChannels;
                    for (int c = 0; c < kChannels; c++) o[c] += back[i * kChannels + c];
                }
            }
        }
        for (size_t i = 0; i < over.size(); i++) {
            const float by = 1.0f / (float) std::max(1, over[i].end - over[i].start);
            for (int c = 0; c < kChannels; c++) out[i * kChannels + c] *= by;
        }
        return out;
    }

  private:
    hsvc::Device &           dev_;
    int                      frames_;
    ggml_context *           ctx_    = nullptr;
    ggml_tensor *            card_   = nullptr;
    ggml_backend_buffer_t    buffer_ = nullptr;
    std::vector<ggml_fp16_t> memory_;
};

// the six maps as [frames][keys], and the insides of the model the later stages read
struct Impression {
    int                       frames = 0;
    std::vector<float>        maps[kHeads];
    std::unique_ptr<Thoughts> last, first;

    float at(int map, int frame, int key) const { return maps[map][(size_t) frame * kKeys + key]; }
};

class Listener {
  public:
    Listener(const hsvc::Weights & w, hsvc::Device & dev, int windows) : w_(w), dev_(dev), shelf_(dev), B_(windows / 2 * 2) {
        offsets_ = w.ints("dt.offsets");
        kinds_   = w.texts("dt.t.layers");
        heads_   = w.u32("dt.t.heads");
        for (size_t i = 0; i < kinds_.size(); i++) {
            const std::string p = "t." + std::to_string(i);
            Layer             l;
            if (kinds_[i] == "lane") l.mix = std::make_unique<LaneMix>(w, p, w.u32(("dt.t." + std::to_string(i) + ".dilation").c_str()), offsets_, kKeys, B_, shelf_);
            if (kinds_[i] == "pitch") l.bias = lane_bias(w, p + ".rel", kKeys, shelf_);
            if (kinds_[i] == "time") widen(p, l);
            layers_.push_back(std::move(l));
        }
        for (int i = 0; i < 2; i++) refine_.push_back(std::make_unique<LaneMix>(w, "t.refine." + std::to_string(i), 1, offsets_, kKeys, B_, shelf_));
        const std::vector<float> k = values(w.get("t.down.w"));
        std::vector<float>       many;
        for (int c = 0; c < kChannels; c++)
            for (int b = 0; b < B_; b++) many.insert(many.end(), k.begin() + c * 3, k.begin() + c * 3 + 3);
        down_ = shelf_.put(GGML_TYPE_F32, many, 1, 3, 1, (int64_t) B_ * kChannels);
        std::vector<int32_t> order;
        const std::vector<int> shifts = w.ints("dt.shifts");
        channels_                     = (int) shifts.size() + 1;
        bins_                         = (int) (w.get("bank.long")->ne[1] + w.get("bank.short")->ne[1]);
        for (int b = 0; b < B_; b++)
            for (int c = 0; c < channels_; c++)
                for (int i = 0; i < kTall; i++) order.push_back((c + 1 < channels_ ? shifts[c] : (int) w.get("bank.long")->ne[1]) + i);
        order_ = shelf_.put(order, (int64_t) channels_ * kTall, B_);
        std::vector<int32_t> places(kFrames / 2);
        for (size_t i = 0; i < places.size(); i++) places[i] = (int32_t) i;
        places_ = shelf_.put(places, kFrames / 2);
        for (auto * t : { &rest_, &rest_half_, &rest_first_ }) *t = shelf_.room(GGML_TYPE_F32, kChannels, kKeys, 1, 3 * kStride);
        shelf_.fill();
    }

    size_t bytes() const { return shelf_.bytes() + (plan_ ? plan_->bytes() : 0); }
    int    windows() const { return B_; }

    // full is every window, half is every other one plus the first layers, that is what sorting into instruments reads
    void run(const Spectrum & sound, Impression & full, Impression * half, bool on_card, const Step & step) {
        const int64_t n = (int64_t) sound.audio().size();
        const int     T = (int) ((n + 319) / 320), count = (int) ((n + kRate * 4 + kRate * 2 - 1) / (kRate * 2));
        if (!plan_ || with_half_ != (half != nullptr)) build(half != nullptr);
        std::vector<float> taper(kFrames), sum(T, 0.0f), sum_half(T, 0.0f);
        for (int i = 0; i < kFrames; i++) taper[i] = (float) (0.5 - 0.5 * std::cos(2 * hsvc::kPi * (i + 1) / (kFrames + 1)));
        for (int k = 0; k < count; k++)
            for (int i = 0; i < kFrames; i++) {
                const int t = start(k) + i;
                if (t < 0 || t >= T) continue;
                sum[t] += taper[i];
                if (k % 2 == 0) sum_half[t] += taper[i];
            }
        for (Impression * to : { &full, half }) {
            if (!to) continue;
            to->frames = T;
            for (auto & m : to->maps) m.assign((size_t) T * kKeys, 0.0f);
            to->last = std::make_unique<Thoughts>(dev_, T, on_card);
        }
        if (half) half->first = std::make_unique<Thoughts>(dev_, T, on_card);
        clear();

        struct Page {
            std::vector<float> seen, weigh, weigh_half;
        };
        auto quiet   = [&](int k) { return k >= count || sound.silent((int64_t) k * kRate * 2 - kRate * 4, (int64_t) (k + B_ - 1) * kRate * 2 + kRate * 4); };
        auto prepare = [&](int k, Page & page) {
            page.seen.resize((size_t) B_ * bins_ * kLong);
            page.weigh.resize((size_t) B_ * kFrames);
            page.weigh_half.resize(page.weigh.size());
            hsvc::parallel_for(B_, [&](int b0, int b1) {
                std::vector<float> rows, line(bins_);
                for (int b = b0; b < b1; b++) {
                    float * o = page.seen.data() + (size_t) b * bins_ * kLong;
                    sound.window((int64_t) (k + b) * kRate * 2 - kRate * 4, kLong, rows);
                    for (int f = 0; f < kLong; f++) {
                        log_row(rows.data() + (size_t) f * bins_, Spectrum::kFloor, line.data(), bins_);
                        for (int i = 0; i < bins_; i++) o[(size_t) i * kLong + f] = line[i];
                    }
                    for (int i = 0; i < kFrames; i++) {
                        const int  t  = start(k + b) + i;
                        const bool in = k + b < count && t >= 0 && t < T;
                        page.weigh[(size_t) i * B_ + b]      = in ? taper[i] / std::max(sum[t], 1e-6f) : 0.0f;
                        page.weigh_half[(size_t) i * B_ + b] = in && b % 2 == 0 ? taper[i] / std::max(sum_half[t], 1e-6f) : 0.0f;
                    }
                }
            });
        };
        // batches with nothing but silence say nothing, the first one still runs to finish the frames before it
        std::vector<int> todo;
        for (int k = 0; k < count; k += B_)
            if (!quiet(k) || (k > 0 && !quiet(k - B_))) todo.push_back(k);
        std::vector<float> said((size_t) kHeads * kKeys * B_ * kFrames);
        Page               page, next;
        if (!todo.empty()) prepare(todo[0], page);
        for (size_t j = 0; j < todo.size(); j++) {
            const int k = todo[j];
            if (j > 0 && k != todo[j - 1] + B_) clear();
            send(in_, page.seen.data());
            send(weigh_, page.weigh.data());
            if (half) send(weigh_half_, page.weigh_half.data());
            std::future<void> ahead;
            if (j + 1 < todo.size()) ahead = std::async(std::launch::async, [&, j] { prepare(todo[j + 1], next); });
            plan_->run();
            ggml_backend_tensor_get(maps_, said.data(), 0, ggml_nbytes(maps_));
            full.last->add(done_, start(k));
            if (half) {
                half->last->add(done_half_, start(k));
                half->first->add(done_first_, start(k));
            }
            for (int i = 0; i < kFrames; i++)
                for (int b = 0; b < B_; b++) {
                    const float a = page.weigh[(size_t) i * B_ + b], h = page.weigh_half[(size_t) i * B_ + b];
                    if (a == 0.0f) continue;
                    const int     t = start(k + b) + i;
                    const float * s = said.data() + ((size_t) i * B_ + b) * kKeys * kHeads;
                    for (int m = 0; m < kHeads; m++) {
                        float * to = full.maps[m].data() + (size_t) t * kKeys;
                        for (int l = 0; l < kKeys; l++) to[l] += s[l * kHeads + m] * a;
                        if (!half || h == 0.0f) continue;
                        to = half->maps[m].data() + (size_t) t * kKeys;
                        for (int l = 0; l < kKeys; l++) to[l] += s[l * kHeads + m] * h;
                    }
                }
            if (ahead.valid()) ahead.get();
            std::swap(page, next);
            if (step) step(std::min(1.0, (double) (k + B_) / count));
        }
    }

    // the plan holds most of the memory, the other models do not need it around
    void rest() { plan_.reset(); }

  private:
    // spectrogram frames and frames of a window, frames until the next one, and the bins the lanes can see
    static constexpr int kLong = 800, kFrames = 400, kStride = 100, kTall = 268, kWide = 64;

    struct Layer {
        std::unique_ptr<LaneMix> mix;
        ggml_tensor *            bias = nullptr, *qkv = nullptr, *qkv_b = nullptr, *out = nullptr;
    };

    static int start(int window) { return window * kStride - 200; }

    void clear() {
        for (ggml_tensor * t : { rest_, rest_half_, rest_first_ }) ggml_backend_tensor_memset(t, 0, 0, ggml_nbytes(t));
    }

    // heads of 46 have no fast attention, with zeros up to 64 they do
    void widen(const std::string & p, Layer & l) {
        const std::vector<float> m = values(w_.get(p + ".qkv.w")), b = values(w_.get(p + ".qkv.b")), o = values(w_.get(p + ".out.w"));
        const int                size = kChannels / heads_, wide = heads_ * kWide;
        std::vector<float>       big((size_t) 3 * wide * kChannels, 0.0f), shift((size_t) 3 * wide, 0.0f), back((size_t) wide * kChannels, 0.0f);
        for (int part = 0; part < 3; part++)
            for (int h = 0; h < heads_; h++)
                for (int i = 0; i < size; i++) {
                    const int from = part * kChannels + h * size + i, to = part * wide + h * kWide + i;
                    std::copy_n(m.begin() + (size_t) from * kChannels, kChannels, big.begin() + (size_t) to * kChannels);
                    shift[to] = b[from];
                }
        for (int c = 0; c < kChannels; c++)
            for (int h = 0; h < heads_; h++) std::copy_n(o.begin() + (size_t) c * kChannels + h * size, size, back.begin() + (size_t) c * wide + h * kWide);
        l.qkv   = shelf_.put(GGML_TYPE_F16, big, kChannels, 3 * wide);
        l.qkv_b = shelf_.put(GGML_TYPE_F32, shift, 3 * wide);
        l.out   = shelf_.put(GGML_TYPE_F16, back, wide, kChannels);
    }

    ggml_tensor * lane(Net & n, const std::string & p, const LaneMix & mix, ggml_tensor * x) {
        ggml_tensor * y = n.linear(p + ".up", n.flat(mix.run(n, x)));
        return n.like(ggml_add(n.c, n.linear(p + ".out", ggml_gelu_erf(n.c, y)), n.flat(x)), x);
    }

    ggml_tensor * time_attention(Net & n, const std::string & p, const Layer & l, ggml_tensor * x) {
        const int64_t C = x->ne[0], P = x->ne[1], B = x->ne[2], T = x->ne[3], wide = heads_ * kWide;
        ggml_tensor * s   = ggml_cont(n.c, ggml_permute(n.c, x, 0, 2, 3, 1));
        ggml_tensor * qkv = ggml_reshape_3d(n.c, ggml_add(n.c, n.mul(l.qkv, n.norm(p + ".ln", n.flat(s))), l.qkv_b), 3 * wide, T, P * B);
        const int     size = (int) (C / heads_);
        ggml_tensor * q    = ggml_rope(n.c, n.third(qkv, 0, heads_), places_, size, GGML_ROPE_TYPE_NEOX);
        ggml_tensor * k    = ggml_rope(n.c, n.third(qkv, 1, heads_), places_, size, GGML_ROPE_TYPE_NEOX);
        q                  = ggml_permute(n.c, q, 0, 2, 1, 3);
        k                  = ggml_cast(n.c, ggml_permute(n.c, k, 0, 2, 1, 3), GGML_TYPE_F16);
        ggml_tensor * v    = ggml_cast(n.c, ggml_permute(n.c, n.third(qkv, 2, heads_), 0, 2, 1, 3), GGML_TYPE_F16);
        ggml_tensor * o    = ggml_flash_attn_ext(n.c, q, k, v, nullptr, 1.0f / std::sqrt((float) size), 0.0f, 0.0f);
        o                  = ggml_add(n.c, ggml_add(n.c, n.mul(l.out, ggml_reshape_2d(n.c, o, wide, T * P * B)), w_.get(p + ".out.b")), n.flat(s));
        return ggml_cont(n.c, ggml_permute(n.c, ggml_reshape_4d(n.c, o, C, T, P, B), 0, 3, 1, 2));
    }

    ggml_tensor * recur(Net & n, const std::string & p, ggml_tensor * x) {
        ggml_tensor * in = n.linear(p + ".gru", n.norm(p + ".ln", n.flat(x)));
        ggml_tensor * h  = n.gru(p + ".gru", ggml_reshape_3d(n.c, in, in->ne[0], x->ne[1] * x->ne[2], x->ne[3]));
        return n.like(ggml_add(n.c, n.linear(p + ".out", n.flat(h)), n.flat(x)), x);
    }

    // windows overlap by three strides, what the next batch still adds to waits in `rest`
    ggml_tensor * lay_over(Net & n, Plan & p, ggml_tensor * x, ggml_tensor * weights, ggml_tensor * rest, int every) {
        const int64_t C = x->ne[0], P = x->ne[1];
        ggml_tensor * y    = ggml_mul(n.c, x, weights);
        ggml_tensor * done = ggml_new_tensor_4d(n.c, GGML_TYPE_F16, C, P, 1, (int64_t) B_ * kStride);
        ggml_set_input(done);
        ggml_set_output(done);
        std::vector<ggml_tensor *> sums;
        for (int j = 0; j < B_ + 3; j++) {
            ggml_tensor * s = j < 3 ? ggml_view_4d(n.c, rest, C, P, 1, kStride, rest->nb[1], rest->nb[2], rest->nb[3], j * kStride * rest->nb[3]) : nullptr;
            for (int part = 0; part < 4; part++) {
                const int b = j - part;
                if (b < 0 || b >= B_ || b % every) continue;
                ggml_tensor * v = ggml_view_4d(n.c, y, C, P, 1, kStride, y->nb[1], y->nb[2], y->nb[3], b * y->nb[2] + part * kStride * y->nb[3]);
                s               = s ? ggml_add(n.c, s, v) : ggml_cont(n.c, v);
            }
            if (!s) s = ggml_scale(n.c, ggml_cont(n.c, ggml_view_4d(n.c, y, C, P, 1, kStride, y->nb[1], y->nb[2], y->nb[3], 0)), 0.0f);
            p.then(s);
            sums.push_back(s);
        }
        for (int j = 0; j < B_ + 3; j++) {
            ggml_tensor * to = j < B_ ? done : rest;
            const size_t  at = (size_t) (j < B_ ? j : j - B_) * kStride * to->nb[3];
            p.then(ggml_cpy(n.c, sums[j], ggml_view_4d(n.c, to, C, P, 1, kStride, to->nb[1], to->nb[2], to->nb[3], at)));
        }
        return done;
    }

    void build(bool with_half) {
        plan_.reset();
        with_half_ = with_half;
        plan_      = std::make_unique<Plan>(dev_, 24000);
        Plan &         p = *plan_;
        Net            n(w_, p, dev_);
        ggml_context * c = n.c;
        const int64_t  C = kChannels, P = kKeys, B = B_;
        in_                  = p.input(GGML_TYPE_F32, kLong, bins_, B);
        weigh_               = p.input(GGML_TYPE_F32, 1, 1, B, kFrames);
        if (with_half) weigh_half_ = p.input(GGML_TYPE_F32, 1, 1, B, kFrames);

        ggml_tensor * rows = ggml_get_rows(c, in_, order_);
        ggml_tensor * stem = ggml_new_tensor_4d(c, GGML_TYPE_F32, C, P, B, kFrames);
        ggml_set_input(stem);
        auto bias = [&](const std::string & name) { return ggml_reshape_3d(c, w_.get(name), 1, 1, w_.get(name)->ne[0]); };
        for (int64_t b = 0; b < B; b++) {
            ggml_tensor * x = ggml_view_3d(c, rows, kLong, kTall, channels_, rows->nb[1], kTall * rows->nb[1], b * rows->nb[2]);
            x               = ggml_add(c, ggml_mul(c, x, ggml_reshape_3d(c, w_.get("t.in.scale"), 1, 1, channels_)), ggml_reshape_3d(c, w_.get("t.in.shift"), 1, 1, channels_));
            x               = ggml_add(c, ggml_conv_2d_direct(c, w_.get("t.stem.0.w"), x, 1, 1, 1, 1, 1, 1), bias("t.stem.0.b"));
            x               = ggml_gelu_erf(c, ggml_cont(c, ggml_permute(c, x, 1, 2, 0, 3)));
            x               = ggml_add(c, ggml_conv_2d_direct(c, w_.get("t.stem.1.w"), ggml_cont(c, ggml_permute(c, x, 2, 0, 1, 3)), 1, 1, 1, 1, 1, 1), bias("t.stem.1.b"));
            x               = ggml_gelu_erf(c, ggml_cont(c, ggml_view_3d(c, x, x->ne[0], x->ne[1], x->ne[2], x->nb[1], x->nb[2], 0)));
            ggml_tensor * k = w_.get("t.stem.2.w");
            x               = ggml_im2col(c, k, x, 2, 3, 1, 1, 1, 1, true, GGML_TYPE_F16);
            x               = ggml_view_2d(c, x, x->ne[0], kFrames * P, x->nb[1], 0);
            x               = ggml_add(c, n.mul(ggml_reshape_2d(c, k, x->ne[0], C), x), w_.get("t.stem.2.b"));
            x               = ggml_permute(c, ggml_reshape_3d(c, x, C, kFrames, P), 0, 2, 1, 3);
            p.then(ggml_cpy(c, x, ggml_view_3d(c, stem, C, P, kFrames, stem->nb[1], stem->nb[3], b * stem->nb[2])));
        }

        ggml_tensor * x = ggml_reshape_3d(c, ggml_cont(c, ggml_permute(c, stem, 3, 0, 2, 1)), P, kFrames, B * C);
        x               = ggml_conv_2d_dw_direct(c, down_, x, 1, 2, 0, 1, 1, 1);
        x               = ggml_cont(c, ggml_permute(c, ggml_reshape_4d(c, x, P, kFrames / 2, B, C), 1, 3, 2, 0));
        x               = ggml_add(c, x, w_.get("t.down.b"));
        for (size_t i = 0; i < kinds_.size(); i++) {
            const std::string at = "t." + std::to_string(i);
            if (kinds_[i] == "lane") x = lane(n, at, *layers_[i].mix, x);
            else if (kinds_[i] == "pitch") x = lane_attention(n, at, x, layers_[i].bias);
            else if (kinds_[i] == "time") x = time_attention(n, at, layers_[i], x);
            else x = recur(n, at, x);
        }
        x = ggml_reshape_3d(c, x, C * P * B, 1, kFrames / 2);
        x = ggml_reshape_4d(c, ggml_repeat_4d(c, x, C * P * B, 2, kFrames / 2, 1), C, P, B, kFrames);
        x = ggml_add(c, ggml_mul(c, ggml_add(c, x, stem), w_.get("t.up.scale")), w_.get("t.up.shift"));
        for (int i = 0; i < 2; i++) x = lane(n, "t.refine." + std::to_string(i), *refine_[i], x);
        maps_ = p.output(ggml_reshape_4d(c, ggml_sigmoid(c, n.linear("t.head", n.flat(x))), kHeads, P, B, kFrames));
        done_ = lay_over(n, p, x, weigh_, rest_, 1);
        if (with_half) {
            done_half_  = lay_over(n, p, x, weigh_half_, rest_half_, 2);
            done_first_ = lay_over(n, p, stem, weigh_half_, rest_first_, 2);
        }
        p.ready();
    }

    const hsvc::Weights &                 w_;
    hsvc::Device &                        dev_;
    Shelf                                 shelf_;
    int                                   B_, heads_ = 0, channels_ = 0, bins_ = 0;
    std::vector<int>                      offsets_;
    std::vector<std::string>              kinds_;
    std::vector<Layer>                    layers_;
    std::vector<std::unique_ptr<LaneMix>> refine_;
    ggml_tensor *                         down_ = nullptr, *order_ = nullptr, *places_ = nullptr, *rest_ = nullptr, *rest_half_ = nullptr, *rest_first_ = nullptr;
    std::unique_ptr<Plan>                 plan_;
    bool                                  with_half_ = false;
    ggml_tensor *                         in_ = nullptr, *weigh_ = nullptr, *weigh_half_ = nullptr, *maps_ = nullptr, *done_ = nullptr, *done_half_ = nullptr, *done_first_ = nullptr;
};

}  // namespace runo::midi
