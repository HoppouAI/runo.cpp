#pragma once

#include "common.cuh"

bool ggml_cuda_flash_attn_ext_volta_supported(int device, const ggml_tensor * dst);
void ggml_cuda_flash_attn_ext_volta(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
