#include "common.cuh"

bool ggml_cuda_snake_block_supported(int device, const ggml_tensor * dst);
void ggml_cuda_op_snake_block(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
