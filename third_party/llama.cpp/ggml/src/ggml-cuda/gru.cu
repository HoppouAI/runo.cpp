// torch gru in both directions, every step is one batched f16 matmul over all sequences and one kernel for the gates
#include "gru.cuh"
#include "convert.cuh"
#include "ggml-impl.h"

template <typename S>
static __global__ void gru_step_kernel(const float * __restrict__ x, const S * __restrict__ s, const float * __restrict__ bias, half * __restrict__ h, float * __restrict__ dst,
        const int H, const int N, const int T, const int t, const uint3 nh, const uint3 nd) {
    const uint32_t idx = blockIdx.x*blockDim.x + threadIdx.x;
    if (idx >= 2u*N*H) {
        return;
    }
    const uint32_t row = fastdiv(idx, nh), i = idx - row*H, d = fastdiv(row, nd), n = row - d*N;
    const int64_t  at  = (int64_t) (d ? T - 1 - t : t)*N + n;
    const float *  xr  = x + at*6*H + d*3*H + i;
    const S *      sr  = s + (int64_t) row*3*H + i;
    const float reset = 1.0f/(1.0f + expf(-xr[0] - ggml_cuda_cast<float>(sr[0]))), keep = 1.0f/(1.0f + expf(-xr[H] - ggml_cuda_cast<float>(sr[H])));
    const float next  = tanhf(xr[2*H] + reset*(ggml_cuda_cast<float>(sr[2*H]) + bias[d*H + i]));
    const float now   = next + keep*(__half2float(h[idx]) - next);
    h[idx] = __float2half(now);
    dst[at*2*H + d*H + i] = now;
}

void ggml_cuda_op_gru(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * x = dst->src[0], * r = dst->src[1], * b = dst->src[2];
    const int H = (int) r->ne[0], N = (int) x->ne[1], T = (int) x->ne[2], total = 2*N*H;
    GGML_ASSERT(r->type == GGML_TYPE_F16 && (int64_t) 2*N*H < INT_MAX/2);

    cudaStream_t   stream = ctx.stream();
    cublasHandle_t blas   = ctx.cublas_handle();
    // volta multiplies f16 faster into floats, same as the mul_mat does it
    const bool wide = ggml_cuda_info().devices[ctx.device].cc == GGML_CUDA_CC_VOLTA;
    const half  one_h = 1.0, none_h = 0.0;
    const float one_f = 1.0f, none_f = 0.0f;

    ggml_cuda_pool_alloc<half>  h(ctx.pool(), total), sh(ctx.pool(), wide ? 1 : (size_t) total*3);
    ggml_cuda_pool_alloc<float> sf(ctx.pool(), wide ? (size_t) total*3 : 1);
    CUDA_CHECK(cudaMemsetAsync(h.get(), 0, (size_t) total*sizeof(half), stream));

    const uint3 nh = init_fastdiv_values(H), nd = init_fastdiv_values(N);
    for (int t = 0; t < T; t++) {
        CUBLAS_CHECK(cublasGemmStridedBatchedEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, 3*H, N, H,
            wide ? (const void *) &one_f : (const void *) &one_h, r->data, CUDA_R_16F, H, (int64_t) 3*H*H, h.get(), CUDA_R_16F, H, (int64_t) N*H,
            wide ? (const void *) &none_f : (const void *) &none_h, wide ? (void *) sf.get() : (void *) sh.get(), wide ? CUDA_R_32F : CUDA_R_16F, 3*H, (int64_t) 3*N*H,
            2, wide ? CUBLAS_COMPUTE_32F : CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        const int blocks = (total + 255)/256;
        if (wide) {
            gru_step_kernel<<<blocks, 256, 0, stream>>>((const float *) x->data, sf.get(), (const float *) b->data, h.get(), (float *) dst->data, H, N, T, t, nh, nd);
        } else {
            gru_step_kernel<<<blocks, 256, 0, stream>>>((const float *) x->data, sh.get(), (const float *) b->data, h.get(), (float *) dst->data, H, N, T, t, nh, nd);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}
