#pragma once

#include "common.cuh"

// f16 weights only: folds the bias, activation and residual adds after a mul_mat into one pass, returns the number of nodes to skip
int ggml_cuda_try_fuse_mul_mat_post(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i);

// true when this mul_mat ends up in cublas with f16 weights and f16 math
bool ggml_cuda_mul_mat_is_cublas_f16(ggml_backend_cuda_context & ctx, const ggml_tensor * dst);

// leaves the f16 result in raw and returns true, or writes floats to dst and returns false on cards that prefer that
bool ggml_cuda_mul_mat_cublas_raw(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, half * raw);
