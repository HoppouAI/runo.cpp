#include "sheetsage/heads.h"

#include "common/weights.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <functional>
#include <thread>

namespace yue2::sheetsage {

namespace {

constexpr int CONV_KERNEL   = 9;
constexpr int CONV_GROUP    = 32;
constexpr int CHUNK_CORE    = 1500;
constexpr int CHUNK_CONTEXT = 375;

inline void add_scaled(float * dst, const float * src, float scale, int n) {
    for (int i = 0; i < n; i++) dst[i] += scale * src[i];
}

// [rows][cols] -> [cols][rows]
std::vector<float> transposed(const std::vector<float> & w, int rows, int cols) {
    std::vector<float> out(w.size());
    for (int r = 0; r < rows; r++) {
        for (int c = 0; c < cols; c++) out[(size_t) c * rows + r] = w[(size_t) r * cols + c];
    }
    return out;
}

// out [frames][size] = bias + x [frames][in] through a transposed weight
void project(const float * x, int frames, int in, const std::vector<float> & w, const std::vector<float> & b, int size, float * out) {
    parallel_for(frames, [&](int t) {
        float * row = out + (size_t) t * size;
        std::copy(b.begin(), b.end(), row);
        const float * xt = x + (size_t) t * in;
        for (int i = 0; i < in; i++) add_scaled(row, w.data() + (size_t) i * size, xt[i], size);
    });
}

void gru_direction(const GruWeights & g, const float * x, int frames, bool reverse, float * out, int stride) {
    const int          H = g.hidden;
    std::vector<float> gi((size_t) frames * 3 * H), gh((size_t) 3 * H), h((size_t) H, 0.0f);
    project(x, frames, g.in, g.w_ih, g.b_ih, 3 * H, gi.data());
    for (int step = 0; step < frames; step++) {
        const int     t = reverse ? frames - 1 - step : step;
        const float * a = gi.data() + (size_t) t * 3 * H;
        std::copy(g.b_hh.begin(), g.b_hh.end(), gh.begin());
        for (int j = 0; j < H; j++) add_scaled(gh.data(), g.w_hh.data() + (size_t) j * 3 * H, h[(size_t) j], 3 * H);
        float * dst = out + (size_t) t * stride;
        for (int j = 0; j < H; j++) {
            const float r = 1.0f / (1.0f + std::exp(-(a[j] + gh[(size_t) j])));
            const float z = 1.0f / (1.0f + std::exp(-(a[H + j] + gh[(size_t) (H + j)])));
            const float n = std::tanh(a[2 * H + j] + r * gh[(size_t) (2 * H + j)]);
            h[(size_t) j] = (1.0f - z) * n + z * h[(size_t) j];
            dst[j]        = h[(size_t) j];
        }
    }
}

std::vector<float> gru_stack(const std::vector<std::array<GruWeights, 2>> & rnn, const float * x, int frames, int width) {
    std::vector<float> in(x, x + (size_t) frames * width), out;
    for (const auto & layer : rnn) {
        const int H = layer[0].hidden;
        out.assign((size_t) frames * 2 * H, 0.0f);
        std::thread back([&] { gru_direction(layer[1], in.data(), frames, true, out.data() + H, 2 * H); });
        gru_direction(layer[0], in.data(), frames, false, out.data(), 2 * H);
        back.join();
        in.swap(out);
    }
    return in;
}

}  // namespace

void parallel_for(int count, const std::function<void(int)> & job) {
    const int workers = std::max(1, std::min({ (int) std::thread::hardware_concurrency(), 16, count }));
    if (workers == 1) {
        for (int i = 0; i < count; i++) job(i);
        return;
    }
    std::atomic<int>         next{ 0 };
    std::vector<std::thread> pool;
    auto                     run = [&] {
        for (int i = next.fetch_add(64); i < count; i = next.fetch_add(64)) {
            for (int j = i; j < std::min(count, i + 64); j++) job(j);
        }
    };
    for (int w = 1; w < workers; w++) pool.emplace_back(run);
    run();
    for (std::thread & t : pool) t.join();
}

void softmax_rows(std::vector<float> & values, int size) {
    for (size_t at = 0; at + (size_t) size <= values.size(); at += (size_t) size) {
        float *     row  = values.data() + at;
        const float peak = *std::max_element(row, row + size);
        double      sum  = 0.0;
        for (int i = 0; i < size; i++) sum += row[i] = std::exp(row[i] - peak);
        for (int i = 0; i < size; i++) row[i] = (float) (row[i] / sum);
    }
}

void sigmoid_all(std::vector<float> & values) {
    for (float & v : values) v = 1.0f / (1.0f + std::exp(-v));
}

void FrameHead::load(const GgufFile & file, const std::string & head, int layers) {
    name                   = head;
    const std::string base = "head." + head + ".";
    conv_b[0]              = tensor_to_f32(file, base + "conv.0.bias");
    hidden                 = (int) conv_b[0].size();
    for (int c = 0; c < 2; c++) {
        conv_w[c] = tensor_to_f32(file, base + "conv." + std::to_string(c) + ".weight");
        conv_b[c] = tensor_to_f32(file, base + "conv." + std::to_string(c) + ".bias");
    }
    rnn.assign((size_t) layers, {});
    for (int l = 0; l < layers; l++) {
        for (int d = 0; d < 2; d++) {
            const std::string p = base + "rnn." + std::to_string(l) + (d ? ".b." : ".f.");
            GruWeights &      g = rnn[(size_t) l][(size_t) d];
            g.b_ih              = tensor_to_f32(file, p + "bias_ih");
            g.b_hh              = tensor_to_f32(file, p + "bias_hh");
            g.hidden            = (int) g.b_ih.size() / 3;
            std::vector<float> ih = tensor_to_f32(file, p + "weight_ih");
            g.in                  = (int) (ih.size() / (size_t) (3 * g.hidden));
            g.w_ih                = transposed(ih, 3 * g.hidden, g.in);
            g.w_hh                = transposed(tensor_to_f32(file, p + "weight_hh"), 3 * g.hidden, g.hidden);
        }
    }
    for (const char * output : { "root", "bass", "key", "binary", "bar", "detail" }) {
        const std::string p = base + "out." + output;
        if (!file.has_tensor(p + ".weight")) continue;
        HeadOutput o;
        o.b    = tensor_to_f32(file, p + ".bias");
        o.size = (int) o.b.size();
        o.w    = transposed(tensor_to_f32(file, p + ".weight"), o.size, hidden);
        out[output] = std::move(o);
    }
}

void FrameHead::states(std::vector<float> & x, int frames, bool chunked) const {
    const int groups = hidden / CONV_GROUP, half = CONV_KERNEL / 2;
    for (int c = 0; c < 2; c++) {
        std::vector<float> y((size_t) frames * hidden);
        // per group, channel major with zero padding, so each tap is one row update over time
        parallel_for(groups, [&](int g) {
            const int          padded = frames + 2 * half;
            std::vector<float> in((size_t) CONV_GROUP * padded, 0.0f), acc((size_t) frames);
            for (int t = 0; t < frames; t++) {
                for (int i = 0; i < CONV_GROUP; i++) in[(size_t) i * padded + half + t] = x[(size_t) t * hidden + g * CONV_GROUP + i];
            }
            for (int o = 0; o < CONV_GROUP; o++) {
                const int     channel = g * CONV_GROUP + o;
                const float * w       = conv_w[c].data() + (size_t) channel * CONV_GROUP * CONV_KERNEL;
                std::fill(acc.begin(), acc.end(), conv_b[c][(size_t) channel]);
                for (int i = 0; i < CONV_GROUP; i++) {
                    for (int k = 0; k < CONV_KERNEL; k++) add_scaled(acc.data(), in.data() + (size_t) i * padded + k, w[i * CONV_KERNEL + k], frames);
                }
                for (int t = 0; t < frames; t++) {
                    const float v                         = acc[(size_t) t];
                    y[(size_t) t * hidden + channel] = x[(size_t) t * hidden + channel] + 0.5f * v * (1.0f + std::erf(v * 0.70710678f));
                }
            }
        });
        x.swap(y);
    }
    if (!chunked || frames <= CHUNK_CORE + 2 * CHUNK_CONTEXT) {
        x = gru_stack(rnn, x.data(), frames, hidden);
        return;
    }
    std::vector<float> out((size_t) frames * hidden);
    for (int s = 0; s < frames; s += CHUNK_CORE) {
        const int lo = std::max(s - CHUNK_CONTEXT, 0), hi = std::min(s + CHUNK_CORE + CHUNK_CONTEXT, frames), end = std::min(s + CHUNK_CORE, frames);
        const std::vector<float> piece = gru_stack(rnn, x.data() + (size_t) lo * hidden, hi - lo, hidden);
        std::copy(piece.begin() + (std::ptrdiff_t) (s - lo) * hidden, piece.begin() + (std::ptrdiff_t) (end - lo) * hidden, out.begin() + (std::ptrdiff_t) s * hidden);
    }
    x.swap(out);
}

std::vector<float> FrameHead::logits(const std::string & output, const std::vector<float> & x, int frames) const {
    const HeadOutput & o = out.at(output);
    std::vector<float> y((size_t) frames * o.size);
    project(x.data(), frames, hidden, o.w, o.b, o.size, y.data());
    return y;
}

}  // namespace yue2::sheetsage
