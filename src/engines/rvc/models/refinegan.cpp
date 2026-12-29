#include <cmath>
#include <algorithm>
#include <stdexcept>

#include "models/synth_graph.h"
#include "nn/ops.h"

namespace rvc::synth {

using namespace nn;

namespace {

constexpr float kSlope = 0.2f;

double bessel_i0(double x) {
    double sum = 1, term = 1;
    for (int k = 1; k < 200 && term > 1e-17 * sum; ++k) {
        term *= (x / (2 * k)) * (x / (2 * k));
        sum += term;
    }
    return sum;
}

// torchaudio sinc_interp_kaiser kernel for an integer downsample, lowpass width 64
std::vector<float> sinc_kernel(int rate, int & width) {
    const double rolloff = 0.9475937167399596, beta = 14.769656459379492, lpw = 64;
    width = static_cast<int>(std::ceil(lpw * rate / rolloff));
    std::vector<float> k(2 * width + rate);
    for (size_t i = 0; i < k.size(); ++i) {
        double t = std::clamp((static_cast<double>(i) - width) / rate * rolloff, -lpw, lpw);
        double window = bessel_i0(beta * std::sqrt(std::max(0.0, 1 - (t / lpw) * (t / lpw)))) / bessel_i0(beta);
        t *= hsvc::kPi;
        k[i] = static_cast<float>((t == 0 ? 1.0 : std::sin(t) / t) * window * rolloff / rate);
    }
    return k;
}

// strided fir as block toeplitz matmuls so the unfolded input stays about 2x the signal
ggml_tensor * sinc_downsample(GraphRun & run, ggml_tensor * x, int rate) {
    auto ctx = run.ctx();
    int width = 0;
    auto h = sinc_kernel(rate, width);
    const int64_t taps = static_cast<int64_t>(h.size()), block = (taps + rate - 1) / rate, span = (block - 1) * rate + taps, hop = block * rate;
    std::vector<float> mat(static_cast<size_t>(span * block), 0.0f);
    for (int64_t i = 0; i < block; ++i)
        for (int64_t k = 0; k < taps; ++k) mat[static_cast<size_t>(i * span + i * rate + k)] = h[k];
    auto m = run.input(mat, {span, block, 1, 1});

    const int64_t t = x->ne[0], ch = x->ne[1], out = (t + rate - 1) / rate, blocks = (out + block - 1) / block;
    const int64_t extra = std::max<int64_t>(0, (blocks - 1) * hop + span - t - 2 * width);
    if (extra > 0) x = ggml_pad(ctx, x, static_cast<int>(extra), 0, 0, 0);
    auto shape = ggml_view_2d(ctx, m, span, 1, m->nb[1], 0);
    auto cols = ggml_im2col(ctx, shape, ggml_reshape_3d(ctx, cont(ctx, x), x->ne[0], 1, ch), static_cast<int>(hop), 0, width, 0, 1, 0, false, GGML_TYPE_F32);
    auto y = ggml_mul_mat(ctx, m, ggml_reshape_2d(ctx, cols, span, cols->ne[1] * ch));
    y = ggml_reshape_2d(ctx, y, block * cols->ne[1], ch);
    return ggml_cont(ctx, ggml_view_2d(ctx, y, out, ch, y->nb[1], 0));
}

ggml_tensor * adain(ggml_context * ctx, ggml_tensor * x, ggml_tensor * weight, float & seed) {
    if (seed >= 0) {
        auto n = gaussian_noise(ctx, x, seed);
        seed += 1;
        x = add(ctx, x, mul(ctx, n, ggml_reshape_2d(ctx, weight, 1, weight->ne[0])));
    }
    return leaky_relu(ctx, x, kSlope);
}

ggml_tensor * parallel_resblock(ggml_context * ctx, const WeightStore & w, ggml_tensor * x, const std::string & p, float & seed) {
    static const int kernels[3] = {3, 7, 11};
    x = conv1d_same(ctx, x, w.get(p + "input_conv.weight"), w.get(p + "input_conv.bias"));
    ggml_tensor * sum = nullptr;
    for (int b = 0; b < 3; ++b) {
        auto q = text("{}blocks.{}.", p, b);
        if (w.get(q + "1.convs1.0.weight")->ne[0] != kernels[b]) throw std::runtime_error("unexpected refinegan kernel size");
        auto y = adain(ctx, x, w.get(q + "0.weight"), seed);
        y = resblock(ctx, w, y, {1, 3, 5}, q + "1.convs1.{}", q + "1.convs2.{}", kSlope);
        y = adain(ctx, y, w.get(q + "2.weight"), seed);
        sum = sum ? add(ctx, sum, y) : y;
    }
    return ggml_scale(ctx, sum, 1.0f / 3);
}

}

ggml_tensor * refinegan_decoder(GraphRun & run, const WeightStore & w, const VoiceConfig & c, ggml_tensor * z, ggml_tensor * har, ggml_tensor * g, float noise_seed) {
    auto ctx = run.ctx();
    const size_t stages = c.upsample_rates.size();
    auto x = conv1d_same(ctx, har, w.get("dec.pre_conv.weight"), w.get("dec.pre_conv.bias"));
    std::vector<ggml_tensor *> downs;
    for (size_t i = 0; i < stages; ++i) {
        x = leaky_relu(ctx, x, kSlope);
        downs.push_back(x);
        x = sinc_downsample(run, x, c.upsample_rates[stages - 1 - i]);
        x = conv1d_same(ctx, x, w.get(text("dec.downsample_blocks.{}.weight", i)), w.get(text("dec.downsample_blocks.{}.bias", i)));
    }
    auto mel = conv1d_same(ctx, z, w.get("dec.mel_conv.weight"), w.get("dec.mel_conv.bias"));
    if (g && w.has("dec.cond.weight")) mel = add_channel_bias(ctx, mel, linear(ctx, g, w.get("dec.cond.weight"), w.get("dec.cond.bias")));
    x = ggml_concat(ctx, mel, x, 1);
    float seed = noise_seed;
    for (size_t i = 0; i < stages; ++i) {
        x = leaky_relu(ctx, x, kSlope);
        x = ggml_interpolate(ctx, x, x->ne[0] * c.upsample_rates[i], x->ne[1], 1, 1, GGML_SCALE_MODE_BILINEAR);
        x = ggml_concat(ctx, x, downs[stages - 1 - i], 1);
        x = parallel_resblock(ctx, w, x, text("dec.upsample_conv_blocks.{}.", i), seed);
    }
    x = conv1d_same(ctx, leaky_relu(ctx, x, kSlope), w.get("dec.conv_post.weight"), w.find("dec.conv_post.bias"));
    return ggml_tanh(ctx, x);
}

}
