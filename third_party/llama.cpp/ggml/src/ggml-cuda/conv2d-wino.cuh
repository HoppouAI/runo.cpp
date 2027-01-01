#pragma once

#include "common.cuh"

// op param a graph sets on a conv 2d to allow winograd for it
#define CONV2D_WINO_PARAM 7

// 3x3 convs with a quarter of the multiplies, false when this one does not fit
bool ggml_cuda_conv2d_wino(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
