#include "conv2d-wino.cuh"
#include "snake-wino.cuh"

using cw_axis = sb_axis<3>;

static constexpr int CW_M = cw_axis::M, CW_N = cw_axis::N, CW_CELLS = CW_N*CW_N;

// bytes the tiles of one round may take, more pictures go in several rounds
static constexpr int64_t CW_ROUND = (int64_t) 192 << 20;

struct cw_shape {
    int w, h, tw, th, tiles;  // tiles of all pictures in the round
};

static __global__ void cw_taps_kernel(const half * __restrict__ w, half * __restrict__ out, const int pairs) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= pairs) {
        return;
    }
    float rows[3][CW_N], col[3], o[CW_N];
#pragma unroll
    for (int y = 0; y < 3; y++) {
        const float d[3] = { __half2float(w[(int64_t) i*9 + y*3]), __half2float(w[(int64_t) i*9 + y*3 + 1]), __half2float(w[(int64_t) i*9 + y*3 + 2]) };
        cw_axis::taps(d, rows[y]);
    }
#pragma unroll
    for (int x = 0; x < CW_N; x++) {
#pragma unroll
        for (int y = 0; y < 3; y++) {
            col[y] = rows[y][x];
        }
        cw_axis::taps(col, o);
#pragma unroll
        for (int y = 0; y < CW_N; y++) {
            out[(int64_t) (y*CW_N + x)*pairs + i] = __float2half(o[y]);
        }
    }
}

static __global__ void cw_data_kernel(const float * __restrict__ in, half * __restrict__ out, const cw_shape s, const int channels) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x, total = s.tiles*channels;
    if (i >= total) {
        return;
    }
    const int     c = i/s.tiles, t = i - c*s.tiles, per = s.tw*s.th, n = t/per, at = t - n*per, ty = at/s.tw, tx = at - ty*s.tw;
    const float * p = in + ((int64_t) n*channels + c)*s.w*s.h;
    float         rows[CW_N][CW_N], d[CW_N], o[CW_N];
#pragma unroll
    for (int y = 0; y < CW_N; y++) {
        const int iy = ty*CW_M - 1 + y;
#pragma unroll
        for (int x = 0; x < CW_N; x++) {
            const int ix = tx*CW_M - 1 + x;
            d[x] = iy >= 0 && iy < s.h && ix >= 0 && ix < s.w ? p[iy*s.w + ix] : 0.0f;
        }
        cw_axis::data(d, rows[y]);
    }
#pragma unroll
    for (int x = 0; x < CW_N; x++) {
#pragma unroll
        for (int y = 0; y < CW_N; y++) {
            d[y] = rows[y][x];
        }
        cw_axis::data(d, o);
#pragma unroll
        for (int y = 0; y < CW_N; y++) {
            out[(int64_t) (y*CW_N + x)*total + i] = __float2half(o[y]);
        }
    }
}

static __global__ void cw_back_kernel(const float * __restrict__ in, float * __restrict__ out, const cw_shape s, const int channels) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x, total = s.tiles*channels;
    if (i >= total) {
        return;
    }
    const int c = i/s.tiles, t = i - c*s.tiles, per = s.tw*s.th, n = t/per, at = t - n*per, ty = at/s.tw, tx = at - ty*s.tw;
    float *   p = out + ((int64_t) n*channels + c)*s.w*s.h;
    float     rows[CW_N][CW_M], d[CW_N], o[CW_M];
#pragma unroll
    for (int y = 0; y < CW_N; y++) {
#pragma unroll
        for (int x = 0; x < CW_N; x++) {
            d[x] = in[(int64_t) (y*CW_N + x)*total + i];
        }
        cw_axis::back(d, rows[y]);
    }
#pragma unroll
    for (int x = 0; x < CW_M; x++) {
#pragma unroll
        for (int y = 0; y < CW_N; y++) {
            d[y] = rows[y][x];
        }
        cw_axis::back(d, o);
        const int ix = tx*CW_M + x;
#pragma unroll
        for (int y = 0; y < CW_M; y++) {
            const int iy = ty*CW_M + y;
            if (ix < s.w && iy < s.h) {
                p[iy*s.w + ix] = o[y];
            }
        }
    }
}

bool ggml_cuda_conv2d_wino(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * w = dst->src[0], * x = dst->src[1];
    const int32_t *     p = (const int32_t *) dst->op_params;
    const auto &        device = ggml_cuda_info().devices[ctx.device];
    const int           ic = (int) x->ne[2], oc = (int) w->ne[3], pictures = (int) x->ne[3];
    if (p[CONV2D_WINO_PARAM] != 1 || !GGML_CUDA_CC_IS_NVIDIA(device.cc) || !fast_fp16_hardware_available(device.cc) || w->type != GGML_TYPE_F16 || w->ne[0] != 3 || w->ne[1] != 3 ||
            p[0] != 1 || p[1] != 1 || p[2] != 1 || p[3] != 1 || p[4] != 1 || p[5] != 1 || ic < 32 || oc < 32 || (int64_t) ic*oc > INT_MAX - 256) {
        return false;
    }
    cw_shape s  = { (int) x->ne[0], (int) x->ne[1], 0, 0, 0 };
    s.tw        = (s.w + CW_M - 1)/CW_M;
    s.th        = (s.h + CW_M - 1)/CW_M;
    const int64_t per = (int64_t) s.tw*s.th, one = per*CW_CELLS*(ic*(int64_t) sizeof(half) + oc*(int64_t) sizeof(float));
    const int     step = (int) std::min<int64_t>(pictures, std::max<int64_t>(1, CW_ROUND/one));
    if (per*step*std::max(ic, oc) > INT_MAX - 256) {
        return false;
    }

    cudaStream_t               stream = ctx.stream();
    cublasHandle_t             cublas = ctx.cublas_handle();
    const int                  pairs  = ic*oc;
    const float                alpha = 1.0f, beta = 0.0f;
    ggml_cuda_pool_alloc<half> taps(ctx.pool(), (int64_t) pairs*CW_CELLS);
    ggml_cuda_pool_alloc<half>  data(ctx.pool(), per*step*ic*CW_CELLS);
    ggml_cuda_pool_alloc<float> made(ctx.pool(), per*step*oc*CW_CELLS);
    cw_taps_kernel<<<(pairs + 255)/256, 256, 0, stream>>>((const half *) w->data, taps.get(), pairs);
    for (int from = 0; from < pictures; from += step) {
        s.tiles         = (int) per*std::min(step, pictures - from);
        const int reads = s.tiles*ic, writes = s.tiles*oc;
        cw_data_kernel<<<(reads + 255)/256, 256, 0, stream>>>((const float *) x->data + (int64_t) from*ic*s.w*s.h, data.get(), s, ic);
        CUBLAS_CHECK(cublasGemmStridedBatchedEx(cublas, CUBLAS_OP_N, CUBLAS_OP_N, s.tiles, oc, ic, &alpha, data.get(), CUDA_R_16F, s.tiles, reads, taps.get(), CUDA_R_16F, ic, pairs,
            &beta, made.get(), CUDA_R_32F, s.tiles, writes, CW_CELLS, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        cw_back_kernel<<<(writes + 255)/256, 256, 0, stream>>>(made.get(), (float *) dst->data + (int64_t) from*oc*s.w*s.h, s, oc);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}
