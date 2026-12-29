#pragma once

#include "common.cuh"

// strided and transposed copies between f32 and f16, same result as the generic one, false when it does not fit
bool ggml_cuda_cpy_fast(ggml_backend_cuda_context & ctx, const ggml_tensor * src, ggml_tensor * dst);
