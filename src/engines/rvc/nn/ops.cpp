#include "nn/ops.h"

#include <cmath>
#include <stdexcept>
#include <string>

namespace rvc::nn {

namespace {
thread_local ConvImpl g_conv = ConvImpl::direct;
}

ConvImpl conv_impl() { return g_conv; }
void set_conv_impl(ConvImpl impl) { g_conv = impl; }

void need(bool ok, const char * what) {
    if (!ok) throw std::runtime_error(std::string("this voice has parts of the wrong size (") + what + ")");
}

ggml_tensor * add(ggml_context * ctx, ggml_tensor * a, ggml_tensor * b) {
    need(ggml_can_repeat(b, a), "add");
    return ggml_add(ctx, a, b);
}

ggml_tensor * mul(ggml_context * ctx, ggml_tensor * a, ggml_tensor * b) {
    need(ggml_can_repeat(b, a), "mul");
    return ggml_mul(ctx, a, b);
}

ggml_tensor * mul_mat(ggml_context * ctx, ggml_tensor * a, ggml_tensor * b) {
    need(a->ne[0] == b->ne[0] && b->ne[2] % a->ne[2] == 0 && b->ne[3] % a->ne[3] == 0, "matmul");
    return ggml_mul_mat(ctx, a, b);
}

ggml_tensor * rows(ggml_context * ctx, ggml_tensor * table, ggml_tensor * index) {
    need(table->ne[2] == 1 && table->ne[3] == 1, "table");
    return ggml_get_rows(ctx, table, index);
}

ggml_tensor * channels(ggml_context * ctx, ggml_tensor * x, int64_t first, int64_t count) {
    need(first >= 0 && count > 0 && first + count <= x->ne[1], "channels");
    return ggml_view_2d(ctx, x, x->ne[0], count, x->nb[1], first * x->nb[1]);
}

ggml_tensor * cont(ggml_context * ctx, ggml_tensor * x) { return ggml_is_contiguous(x) ? x : ggml_cont(ctx, x); }

ggml_tensor * transpose(ggml_context * ctx, ggml_tensor * x) { return ggml_cont(ctx, ggml_transpose(ctx, x)); }

ggml_tensor * add_channel_bias(ggml_context * ctx, ggml_tensor * x, ggml_tensor * b) {
    if (!b) return x;
    return add(ctx, x, ggml_reshape_2d(ctx, b, 1, ggml_nelements(b)));
}

ggml_tensor * conv1d(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, ggml_tensor * b, int stride, int pad, int dilation) {
    x = cont(ctx, x);
    need(pad >= 0 && stride > 0 && dilation > 0 && w->ne[3] == 1 && w->ne[1] == x->ne[1] && x->ne[2] == 1 && x->ne[0] + 2 * pad >= (w->ne[0] - 1) * dilation + 1, "conv");
    if (g_conv == ConvImpl::im2col) {
        auto cols = ggml_im2col(ctx, w, x, stride, 0, pad, 0, dilation, 0, false, GGML_TYPE_F32);
        auto y = ggml_mul_mat(ctx, ggml_reshape_2d(ctx, cols, cols->ne[0], cols->ne[1]), ggml_reshape_2d(ctx, w, w->ne[0] * w->ne[1], w->ne[2]));
        return add_channel_bias(ctx, y, b);
    }
    auto k = ggml_reshape_4d(ctx, w, w->ne[0], 1, w->ne[1], w->ne[2]);
    auto in = ggml_reshape_4d(ctx, x, x->ne[0], 1, x->ne[1], 1);
    auto y = ggml_conv_2d_direct(ctx, k, in, stride, 1, pad, 0, dilation, 1);
    y = ggml_reshape_2d(ctx, y, y->ne[0], y->ne[2]);
    return add_channel_bias(ctx, y, b);
}

ggml_tensor * conv1d_same(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, ggml_tensor * b, int dilation) {
    int pad = static_cast<int>((w->ne[0] - 1) * dilation / 2);
    return conv1d(ctx, x, w, b, 1, pad, dilation);
}

ggml_tensor * conv_transpose1d(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, ggml_tensor * b, int stride, int pad, int out_pad) {
    const int64_t k = w->ne[0], oc = w->ne[1], ic = w->ne[2], t = x->ne[0];
    need(ic == x->ne[1] && w->ne[3] == 1 && k >= stride && pad >= 0 && 2 * pad < k, "upsample");
    auto wt = ggml_cont(ctx, ggml_transpose(ctx, ggml_reshape_2d(ctx, w, k * oc, ic)));
    auto cols = ggml_mul_mat(ctx, wt, transpose(ctx, x));
    int64_t full = (t - 1) * stride + k, len = full - 2 * pad + out_pad;
    ggml_tensor * y;
    if (out_pad == 0) {
        y = ggml_col2im_1d(ctx, cols, stride, static_cast<int>(oc), pad);
    } else {
        y = ggml_col2im_1d(ctx, cols, stride, static_cast<int>(oc), 0);
        if (pad + len > full) y = ggml_pad(ctx, y, static_cast<int>(pad + len - full), 0, 0, 0);
        y = ggml_cont(ctx, ggml_view_2d(ctx, y, len, oc, y->nb[1], pad * y->nb[0]));
    }
    return add_channel_bias(ctx, y, b);
}

ggml_tensor * linear(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, ggml_tensor * b) {
    int64_t in = x->ne[0];
    need(ggml_nelements(w) % in == 0, "linear");
    auto y = ggml_mul_mat(ctx, ggml_reshape_2d(ctx, w, in, ggml_nelements(w) / in), x);
    return b ? add(ctx, y, b) : y;
}

ggml_tensor * layer_norm(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, ggml_tensor * b, float eps) {
    auto y = ggml_norm(ctx, x, eps);
    if (w) y = mul(ctx, y, w);
    if (b) y = add(ctx, y, b);
    return y;
}

ggml_tensor * leaky_relu(ggml_context * ctx, ggml_tensor * x, float slope) { return ggml_leaky_relu(ctx, x, slope, false); }

ggml_tensor * gaussian_noise(ggml_context * ctx, ggml_tensor * like, float seed) {
    const int64_t n0 = like->ne[0], n1 = like->ne[1];
    auto fract = [&](ggml_tensor * x) { return ggml_sub(ctx, x, ggml_floor(ctx, x)); };
    auto hash = [&](ggml_tensor * x) { return fract(ggml_scale(ctx, ggml_sin(ctx, x), 1013.71f)); };
    // keep sin arguments small, gpu sin falls apart on big ones
    auto t = ggml_arange(ctx, 0, static_cast<float>(n0), 1);
    auto hi = ggml_floor(ctx, ggml_scale(ctx, t, 1.0f / 1024));
    auto lo = ggml_reshape_2d(ctx, ggml_sub(ctx, t, ggml_scale(ctx, hi, 1024)), n0, 1);
    auto hi2 = ggml_repeat(ctx, ggml_reshape_2d(ctx, hi, n0, 1), like);
    auto c = ggml_reshape_2d(ctx, ggml_arange(ctx, 0, static_cast<float>(n1), 1), 1, n1);
    float phase = seed * 0.618034f;
    phase = (phase - std::floor(phase)) * 6.2831853f;
    auto uniform = [&](float a, float b, float d, float off) {
        auto r1 = hash(ggml_scale_bias(ctx, lo, a, off));
        auto r2 = hash(ggml_add(ctx, ggml_scale_bias(ctx, hi2, b, phase + off), ggml_scale(ctx, c, d)));
        auto mix = ggml_add(ctx, ggml_scale(ctx, r2, 47.31f), ggml_scale(ctx, r1, 31.73f));
        auto u = fract(ggml_add(ctx, ggml_add(ctx, hash(mix), r2), r1));
        return ggml_scale_bias(ctx, u, 0.9999f, 0.00005f);
    };
    auto u1 = uniform(0.3719f, 0.2903f, 0.5309f, 0.1f), u2 = uniform(0.4313f, 0.3371f, 0.4817f, 1.9f);
    auto radius = ggml_sqrt(ctx, ggml_scale(ctx, ggml_log(ctx, u1), -2.0f));
    return ggml_mul(ctx, radius, ggml_cos(ctx, ggml_scale(ctx, u2, 6.2831853f)));
}

}
