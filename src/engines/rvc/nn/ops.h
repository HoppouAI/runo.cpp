#pragma once

#include <cstdint>

#include "ggml.h"

namespace rvc::nn {

enum class ConvImpl { direct, im2col };
ConvImpl conv_impl();
void set_conv_impl(ConvImpl impl);

// ggml stops the whole process on a wrong shape, a broken voice file should only fail its own job
void need(bool ok, const char * what);
ggml_tensor * add(ggml_context * ctx, ggml_tensor * a, ggml_tensor * b);
ggml_tensor * mul(ggml_context * ctx, ggml_tensor * a, ggml_tensor * b);
ggml_tensor * mul_mat(ggml_context * ctx, ggml_tensor * a, ggml_tensor * b);
ggml_tensor * rows(ggml_context * ctx, ggml_tensor * table, ggml_tensor * index);
// channels [first, first + count) of a time-fast tensor
ggml_tensor * channels(ggml_context * ctx, ggml_tensor * x, int64_t first, int64_t count);

// time-fast tensors are [T, C], channel-fast tensors are [C, T]
ggml_tensor * cont(ggml_context * ctx, ggml_tensor * x);
ggml_tensor * transpose(ggml_context * ctx, ggml_tensor * x);
ggml_tensor * add_channel_bias(ggml_context * ctx, ggml_tensor * x, ggml_tensor * b);

ggml_tensor * conv1d(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, ggml_tensor * b, int stride = 1, int pad = 0, int dilation = 1);
ggml_tensor * conv1d_same(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, ggml_tensor * b, int dilation = 1);
ggml_tensor * conv_transpose1d(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, ggml_tensor * b, int stride, int pad, int out_pad = 0);

ggml_tensor * linear(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, ggml_tensor * b);
ggml_tensor * layer_norm(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, ggml_tensor * b, float eps);
ggml_tensor * leaky_relu(ggml_context * ctx, ggml_tensor * x, float slope);

// standard normal noise shaped like a 2d tensor, built from a sine hash since ggml has no rng op
ggml_tensor * gaussian_noise(ggml_context * ctx, ggml_tensor * like, float seed);

}
