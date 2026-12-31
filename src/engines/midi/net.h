// graph pieces the note models share: lane blocks, attention, both ways of running a gru, and graphs that run many times
#pragma once

#include "../hsvc/dsp.h"
#include "../hsvc/net.h"

#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace runo::midi {

inline std::vector<float> values(ggml_tensor * t) {
    std::vector<float> out(ggml_nelements(t));
    if (t->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> half(out.size());
        ggml_backend_tensor_get(t, half.data(), 0, ggml_nbytes(t));
        ggml_fp16_to_fp32_row(half.data(), out.data(), (int64_t) out.size());
    } else {
        ggml_backend_tensor_get(t, out.data(), 0, ggml_nbytes(t));
    }
    return out;
}

// tensors worked out from the weights once, they stay on the card
class Shelf {
  public:
    explicit Shelf(hsvc::Device & dev) : dev_(dev) { ctx_ = ggml_init({ ggml_tensor_overhead() * 256, nullptr, true }); }

    ~Shelf() {
        if (buffer_) ggml_backend_buffer_free(buffer_);
        ggml_free(ctx_);
    }

    Shelf(const Shelf &)             = delete;
    Shelf & operator=(const Shelf &) = delete;

    ggml_tensor * room(ggml_type type, int64_t a, int64_t b = 1, int64_t c = 1, int64_t d = 1) { return ggml_new_tensor_4d(ctx_, type, a, b, c, d); }

    ggml_tensor * put(ggml_type type, const std::vector<float> & data, int64_t a, int64_t b = 1, int64_t c = 1, int64_t d = 1) {
        ggml_tensor *        t = room(type, a, b, c, d);
        std::vector<uint8_t> raw(ggml_nbytes(t));
        if (ggml_nelements(t) != (int64_t) data.size()) throw std::runtime_error("a table has the wrong size");
        if (type == GGML_TYPE_F16) ggml_fp32_to_fp16_row(data.data(), (ggml_fp16_t *) raw.data(), (int64_t) data.size());
        else memcpy(raw.data(), data.data(), raw.size());
        waiting_.push_back({ t, std::move(raw) });
        return t;
    }

    ggml_tensor * put(const std::vector<int32_t> & data, int64_t a, int64_t b = 1) {
        ggml_tensor *        t = room(GGML_TYPE_I32, a, b);
        std::vector<uint8_t> raw(ggml_nbytes(t));
        memcpy(raw.data(), data.data(), raw.size());
        waiting_.push_back({ t, std::move(raw) });
        return t;
    }

    void fill() {
        buffer_ = ggml_backend_alloc_ctx_tensors(ctx_, dev_.gpu);
        if (!buffer_) throw std::runtime_error("out of memory loading the note models");
        ggml_backend_buffer_set_usage(buffer_, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        for (auto & [t, raw] : waiting_) ggml_backend_tensor_set(t, raw.data(), 0, raw.size());
        waiting_.clear();
    }

    size_t bytes() const { return buffer_ ? ggml_backend_buffer_get_size(buffer_) : 0; }

    hsvc::Device & device() { return dev_; }

  private:
    hsvc::Device &                                         dev_;
    ggml_context *                                             ctx_    = nullptr;
    ggml_backend_buffer_t                                      buffer_ = nullptr;
    std::vector<std::pair<ggml_tensor *, std::vector<uint8_t>>> waiting_;
};

// one graph that gets its memory once and can run again with other inputs
class Plan {
  public:
    ggml_context * ctx;

    Plan(hsvc::Device & dev, int nodes) : dev_(dev), nodes_(nodes) {
        ctx   = ggml_init({ ggml_tensor_overhead() * (size_t) nodes + ggml_graph_overhead_custom(nodes, false), nullptr, true });
        graph = ggml_new_graph_custom(ctx, nodes, false);
    }

    ~Plan() {
        if (alloc_) ggml_gallocr_free(alloc_);
        ggml_free(ctx);
    }

    Plan(const Plan &)             = delete;
    Plan & operator=(const Plan &) = delete;

    ggml_tensor * input(ggml_type type, int64_t a, int64_t b = 1, int64_t c = 1, int64_t d = 1) {
        ggml_tensor * t = ggml_new_tensor_4d(ctx, type, a, b, c, d);
        ggml_set_input(t);
        return t;
    }

    void then(ggml_tensor * t) { ggml_build_forward_expand(graph, t); }

    ggml_tensor * output(ggml_tensor * t) {
        ggml_set_output(t);
        then(t);
        return t;
    }

    void ready() {
        for (int i = 0; i < ggml_graph_n_nodes(graph); i++) {
            ggml_tensor * t = ggml_graph_node(graph, i);
            if (!ggml_backend_supports_op(dev_.gpu, t)) throw std::runtime_error(std::string("this card cannot run ") + ggml_op_name(t->op) + " for the note models");
        }
        alloc_ = ggml_gallocr_new(ggml_backend_get_default_buffer_type(dev_.gpu));
        if (!alloc_ || !ggml_gallocr_alloc_graph(alloc_, graph)) throw std::runtime_error("out of memory listening for notes");
    }

    void run() {
        if (ggml_backend_graph_compute(dev_.gpu, graph) != GGML_STATUS_SUCCESS) throw std::runtime_error("the note model failed to run");
    }

    size_t bytes() const { return alloc_ ? ggml_gallocr_get_buffer_size(alloc_, 0) : 0; }

    ggml_cgraph * graph;

  private:
    hsvc::Device &  dev_;
    int             nodes_;
    ggml_gallocr_t  alloc_ = nullptr;
};

inline void send(ggml_tensor * t, const void * data) { ggml_backend_tensor_set(t, data, 0, ggml_nbytes(t)); }

// layers by the name their weights have in the file
struct Net {
    const hsvc::Weights & w;
    ggml_context *        c;
    ggml_cgraph *         graph;
    ggml_backend_t        backend;

    Net(const hsvc::Weights & weights, Plan & p, hsvc::Device & dev) : w(weights), c(p.ctx), graph(p.graph), backend(dev.gpu) {}
    Net(const hsvc::Weights & weights, hsvc::Graph & g) : w(weights), c(g.ctx), graph(nullptr), backend(g.dev.gpu) {}

    // rotary positions for places that are not whole numbers, x is [size, heads, length] and the angles [turned / 2, 1, length]
    ggml_tensor * turn(ggml_tensor * x, ggml_tensor * cosines, ggml_tensor * sines) {
        const int64_t half = cosines->ne[0], left = x->ne[0] - 2 * half;
        auto          part = [&](int64_t from, int64_t size) { return ggml_view_3d(c, x, size, x->ne[1], x->ne[2], x->nb[1], x->nb[2], from * x->nb[0]); };
        ggml_tensor * a = part(0, half), * b = part(half, half);
        ggml_tensor * y = ggml_concat(c, ggml_sub(c, ggml_mul(c, a, cosines), ggml_mul(c, b, sines)), ggml_add(c, ggml_mul(c, a, sines), ggml_mul(c, b, cosines)), 0);
        return left > 0 ? ggml_concat(c, y, part(2 * half, left), 0) : y;
    }

    ggml_tensor * mul(ggml_tensor * m, ggml_tensor * x) {
        ggml_tensor * y = ggml_mul_mat(c, m, x);
        ggml_mul_mat_set_hint(y, GGML_HINT_F16_BULK);
        return y;
    }

    ggml_tensor * linear(const std::string & p, ggml_tensor * x) {
        ggml_tensor * y = mul(w.get(p + ".w"), x);
        return w.has(p + ".b") ? ggml_add(c, y, w.get(p + ".b")) : y;
    }

    ggml_tensor * norm(const std::string & p, ggml_tensor * x, float eps = 1e-5f) { return ggml_add(c, ggml_mul(c, ggml_norm(c, x, eps), w.get(p + ".w")), w.get(p + ".b")); }

    ggml_tensor * rms(const std::string & p, ggml_tensor * x) { return ggml_mul(c, ggml_rms_norm(c, x, 1e-6f), w.get(p)); }

    ggml_tensor * flat(ggml_tensor * x) { return ggml_reshape_2d(c, x, x->ne[0], ggml_nelements(x) / x->ne[0]); }

    ggml_tensor * like(ggml_tensor * x, ggml_tensor * shape) { return ggml_reshape(c, x, shape); }

    // x is [6H, sequences, steps], see ggml_gru, cards without that op get every step spelled out
    ggml_tensor * gru(const std::string & p, ggml_tensor * x) {
        ggml_tensor * r = w.get(p + ".r"), * b = w.get(p + ".rb");
        ggml_tensor * y = ggml_gru(c, x, r, b);
        if (ggml_backend_supports_op(backend, y)) return y;
        const int64_t H = r->ne[0], N = x->ne[1], T = x->ne[2];
        // all steps forward, then all steps backward, so one view reaches step t of both
        auto          both = [&](ggml_tensor * t, int64_t k) { return ggml_view_3d(c, t, t->ne[0], N, 2, t->nb[1], (2 * T - 1 - 2 * k) * t->nb[2], k * t->nb[2]); };
        auto          half = [&](int d) { return ggml_view_3d(c, x, 3 * H, N, T, x->nb[1], x->nb[2], d * 3 * H * x->nb[0]); };
        ggml_tensor * in   = ggml_concat(c, ggml_cont(c, half(0)), ggml_cont(c, half(1)), 2);
        b                  = ggml_reshape_3d(c, b, H, 1, 2);
        ggml_tensor * out = ggml_new_tensor_3d(c, GGML_TYPE_F32, H, N, 2 * T), * h = nullptr;
        ggml_set_input(out);
        ggml_build_forward_expand(graph, in);
        auto part = [&](ggml_tensor * t, int64_t from, int64_t size) { return ggml_view_3d(c, t, size, N, 2, t->nb[1], t->nb[2], from * t->nb[0]); };
        for (int64_t t = 0; t < T; t++) {
            ggml_tensor * now  = both(in, t);
            ggml_tensor * s    = h ? ggml_mul_mat(c, r, h) : ggml_scale(c, now, 0.0f);
            ggml_tensor * gate = ggml_sigmoid(c, ggml_add(c, part(s, 0, 2 * H), part(now, 0, 2 * H)));
            ggml_tensor * next = ggml_tanh(c, ggml_add(c, ggml_mul(c, ggml_add(c, part(s, 2 * H, H), b), part(gate, 0, H)), part(now, 2 * H, H)));
            ggml_tensor * keep = part(gate, H, H);
            h = h ? ggml_add(c, next, ggml_mul(c, ggml_sub(c, h, next), keep)) : ggml_sub(c, next, ggml_mul(c, next, keep));
            ggml_build_forward_expand(graph, ggml_cpy(c, h, both(out, t)));
        }
        return ggml_concat(c, ggml_view_3d(c, out, H, N, T, out->nb[1], out->nb[2], 0), ggml_view_3d(c, out, H, N, T, out->nb[1], out->nb[2], T * out->nb[2]), 0);
    }

    // queries, keys and values as [size, heads, length, batch] out of one projection
    ggml_tensor * third(ggml_tensor * qkv, int which, int64_t heads) {
        const int64_t size = qkv->ne[0] / 3 / heads;
        return ggml_view_4d(c, qkv, size, heads, qkv->ne[1], qkv->ne[2], size * qkv->nb[0], qkv->nb[1], qkv->nb[2], (size_t) which * size * heads * qkv->nb[0]);
    }

    // small lengths only, the scores are written out, bias is [length, length, heads] or null
    ggml_tensor * attend(ggml_tensor * q, ggml_tensor * k, ggml_tensor * v, ggml_tensor * bias, float scale, bool half = true) {
        const ggml_type type = half ? GGML_TYPE_F16 : GGML_TYPE_F32;
        const int64_t   size = q->ne[0], heads = q->ne[1], length = q->ne[2], batch = q->ne[3];
        q                    = ggml_cont(c, ggml_permute(c, q, 0, 2, 1, 3));
        k                    = half ? ggml_cast(c, ggml_permute(c, k, 0, 2, 1, 3), type) : ggml_cont(c, ggml_permute(c, k, 0, 2, 1, 3));
        v                    = half ? ggml_cast(c, ggml_permute(c, v, 1, 2, 0, 3), type) : ggml_cont(c, ggml_permute(c, v, 1, 2, 0, 3));
        ggml_tensor * a      = ggml_soft_max_ext(c, ggml_mul_mat(c, k, q), bias, scale, 0.0f);
        ggml_tensor * o      = ggml_mul_mat(c, v, a);
        return ggml_reshape_3d(c, ggml_cont(c, ggml_permute(c, o, 0, 2, 1, 3)), size * heads, length, batch);
    }
};

// a depthwise conv over time and taps over the lanes, cards without an op for that get the taps as one matrix per channel
struct LaneMix {
    ggml_tensor *    kernel, *mix, *bias;
    int              dilation;
    std::vector<int> offsets;
    bool             direct;

    LaneMix(const hsvc::Weights & w, const std::string & p, int step, const std::vector<int> & away, int lanes, int windows, Shelf & shelf) : dilation(step), offsets(away) {
        const std::vector<float> k = values(w.get(p + ".dw.w")), b = values(w.get(p + ".dw.b")), taps = values(w.get(p + ".taps"));
        const int                C = (int) b.size(), wide = (int) k.size() / C, n = (int) offsets.size();
        direct = supported(shelf.device(), C, wide, n);
        if (direct) {
            auto turned = [&](const std::vector<float> & from, int size) {
                std::vector<float> to(from.size());
                for (int c = 0; c < C; c++)
                    for (int i = 0; i < size; i++) to[(size_t) i * C + c] = from[(size_t) c * size + i];
                return shelf.put(GGML_TYPE_F32, to, C, size);
            };
            kernel = turned(k, wide);
            mix    = turned(taps, n);
            bias   = shelf.put(GGML_TYPE_F32, b, C);
            return;
        }
        std::vector<float>       many((size_t) wide * windows * C), m((size_t) lanes * lanes * C, 0.0f), shift((size_t) lanes * C);
        for (int c = 0; c < C; c++) {
            for (int i = 0; i < windows; i++) std::copy_n(k.begin() + (size_t) c * wide, wide, many.begin() + ((size_t) c * windows + i) * wide);
            for (int to = 0; to < lanes; to++) {
                float * row = m.data() + ((size_t) c * lanes + to) * lanes;
                row[to] += 1;
                for (int o = 0; o < n; o++) {
                    const int from = to + offsets[o];
                    if (from >= 0 && from < lanes) row[from] += taps[(size_t) c * n + o];
                }
                double sum = 0;
                for (int from = 0; from < lanes; from++) sum += row[from];
                shift[(size_t) c * lanes + to] = (float) (sum * b[c]);
            }
        }
        kernel = shelf.put(GGML_TYPE_F32, many, 1, wide, 1, (int64_t) windows * C);
        mix    = shelf.put(GGML_TYPE_F16, m, lanes, lanes, C);
        bias   = shelf.put(GGML_TYPE_F32, shift, lanes, 1, C);
    }

    // x is [channels, lanes, windows, frames] and so is the result
    ggml_tensor * run(Net & n, ggml_tensor * x) const {
        if (direct) return ggml_lane_conv(n.c, x, kernel, mix, bias, dilation, offsets.data());
        const int64_t C = x->ne[0], P = x->ne[1], B = x->ne[2], T = x->ne[3];
        ggml_tensor * y = ggml_cont(n.c, ggml_permute(n.c, x, 3, 0, 2, 1));
        y               = ggml_conv_2d_dw_direct(n.c, kernel, ggml_reshape_3d(n.c, y, P, T, B * C), 1, 1, 0, (int) (kernel->ne[1] / 2) * dilation, 1, dilation);
        y               = ggml_add(n.c, n.mul(mix, ggml_reshape_3d(n.c, y, P, T * B, C)), bias);
        return ggml_cont(n.c, ggml_permute(n.c, ggml_reshape_4d(n.c, y, P, T, B, C), 1, 3, 2, 0));
    }

  private:
    static bool supported(hsvc::Device & dev, int C, int wide, int taps) {
        if (taps >= GGML_MAX_OP_PARAMS / 4) return false;
        const std::vector<int> none(taps, 0);
        ggml_context *         c = ggml_init({ ggml_tensor_overhead() * 8, nullptr, true });
        auto                   t = [&](int n) { return ggml_new_tensor_2d(c, GGML_TYPE_F32, C, n); };
        const bool             yes = ggml_backend_supports_op(dev.gpu, ggml_lane_conv(c, t(1), t(wide), t(taps), t(1), 1, none.data()));
        ggml_free(c);
        return yes;
    }
};

// how far apart two lanes are decides the bias, one row of it per head
inline ggml_tensor * lane_bias(const hsvc::Weights & w, const std::string & name, int lanes, Shelf & shelf) {
    ggml_tensor *            t   = w.get(name);
    const std::vector<float> rel = values(t);
    const int                span = (int) t->ne[0], heads = (int) t->ne[1], middle = (span - 1) / 2;
    std::vector<float>       m((size_t) lanes * lanes * heads);
    for (int h = 0; h < heads; h++)
        for (int i = 0; i < lanes; i++)
            for (int j = 0; j < lanes; j++) m[((size_t) h * lanes + i) * lanes + j] = rel[(size_t) h * span + j - i + middle];
    return shelf.put(GGML_TYPE_F32, m, lanes, lanes, heads);
}

// lanes of every frame look at each other
inline ggml_tensor * lane_attention(Net & n, const std::string & p, ggml_tensor * x, ggml_tensor * bias) {
    const int64_t C = x->ne[0], P = x->ne[1], heads = bias->ne[2];
    ggml_tensor * qkv = n.linear(p + ".qkv", n.norm(p + ".ln", n.flat(x)));
    qkv               = ggml_reshape_3d(n.c, qkv, 3 * C, P, x->ne[2] * x->ne[3]);
    ggml_tensor * o   = n.attend(n.third(qkv, 0, heads), n.third(qkv, 1, heads), n.third(qkv, 2, heads), bias, 1.0f / std::sqrt((float) (C / heads)));
    return n.like(ggml_add(n.c, n.linear(p + ".out", n.flat(o)), n.flat(x)), x);
}

}  // namespace runo::midi
