#pragma once

#include "common.cuh"

// 3x3 convs between channels first tensors done as one mul_mat without the transposes around them, returns the number of nodes to skip
int ggml_cuda_try_fuse_conv2d_flat(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i);
