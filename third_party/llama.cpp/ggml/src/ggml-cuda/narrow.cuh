#pragma once

#include "common.cuh"

// f32 results that only f16 mul_mats read are written as f16 right away, ctx.narrow remembers which tensors hold that

// only graphs with a GGML_HINT_F16_BULK mul_mat get any of this, everything else keeps its exact results
void ggml_cuda_narrow_begin(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph);

// true and marked when everything that reads node i is such a mul_mat
bool ggml_cuda_narrow_mark(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);

// index of the next node that computes something, n_nodes when there is none
int ggml_cuda_next_real(const ggml_cgraph * cgraph, int i);

// returns the number of nodes to skip
int ggml_cuda_try_fuse_narrow(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i);
