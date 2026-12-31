#include "common.cuh"

bool ggml_cuda_gdn_mix_supported(int device, const ggml_tensor * dst);
void ggml_cuda_op_gdn_mix(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
