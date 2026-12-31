#include "snake-block.cuh"
#include "convert.cuh"
#include "ggml-impl.h"
#include "snake-wino.cuh"

// tiles per matmul, more only takes more scratch memory
static constexpr int SB_TILES = 4096;

struct __align__(8) sb_four {
    half2 lo, hi;
};

// a stretch of n tiles, kf of them fit along the frequency axis
struct sb_strip {
    int F, T, kf, first, n;
};

bool ggml_cuda_snake_block_supported(int device, const ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[device].cc;
    return GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_VOLTA && dst->src[0]->ne[0] % 4 == 0;
}

static __device__ __forceinline__ float sb_snake(float v, float alpha, float beta) {
    const float s = __sinf(v*alpha);
    return v + s*s*beta;
}

template <typename T, int RT, int RF>
static __global__ void sb_taps_kernel(const T * w, half * dst, const int C, const int O) {
    using AT = sb_axis<RT>;
    using AF = sb_axis<RF>;
    const int c = blockIdx.x*blockDim.x + threadIdx.x, o = blockIdx.y;
    if (c >= C) {
        return;
    }
    const T * src = w + ((int64_t) o*C + c)*RT*RF;
    float     m[RT][AF::N];
#pragma unroll
    for (int i = 0; i < RT; i++) {
        float d[RF];
#pragma unroll
        for (int j = 0; j < RF; j++) {
            d[j] = src[i*RF + j];
        }
        AF::taps(d, m[i]);
    }
#pragma unroll
    for (int p = 0; p < AF::N; p++) {
        float d[RT], v[AT::N];
#pragma unroll
        for (int i = 0; i < RT; i++) {
            d[i] = m[i][p];
        }
        AT::taps(d, v);
#pragma unroll
        for (int a = 0; a < AT::N; a++) {
            dst[((int64_t) (a*AF::N + p)*O + o)*C + c] = __float2half(v[a]);
        }
    }
}

// [point, channel, tile] out of planes padded by one, the snake goes on while reading
template <int RT, int RF, bool snake>
static __global__ void sb_data_kernel(const half * x, const float * alpha, const float * beta, half * dst, const sb_strip s, const int C) {
    using AT = sb_axis<RT>;
    using AF = sb_axis<RF>;
    const int tile = blockIdx.x*32 + threadIdx.x, c = blockIdx.y*blockDim.y + threadIdx.y;
    if (tile >= s.n || c >= C) {
        return;
    }
    const int    qt = (s.first + tile)/s.kf, qf = s.first + tile - qt*s.kf;
    const int    t0 = qt*AT::M - 1, f0 = qf*AF::M - 1;
    const half * src = x + (int64_t) c*s.T*s.F;
    float        al[AF::N], be[AF::N], m[AT::N][AF::N];
    if (snake) {
#pragma unroll
        for (int j = 0; j < AF::N; j++) {
            const int f = min(max(f0 + j, 0), s.F - 1);
            al[j] = alpha[f];
            be[j] = beta[f];
        }
    }
#pragma unroll
    for (int i = 0; i < AT::N; i++) {
        const int  t  = t0 + i;
        const bool in = t >= 0 && t < s.T;
        float      d[AF::N];
#pragma unroll
        for (int j = 0; j < AF::N; j++) {
            const int f = f0 + j;
            float     v = in && f >= 0 && f < s.F ? __half2float(src[(int64_t) t*s.F + f]) : 0.0f;
            d[j] = snake ? sb_snake(v, al[j], be[j]) : v;
        }
        AF::data(d, m[i]);
    }
#pragma unroll
    for (int p = 0; p < AF::N; p++) {
        float d[AT::N], v[AT::N];
#pragma unroll
        for (int i = 0; i < AT::N; i++) {
            d[i] = m[i][p];
        }
        AT::data(d, v);
#pragma unroll
        for (int a = 0; a < AT::N; a++) {
            dst[((int64_t) (a*AF::N + p)*C + c)*s.n + tile] = __float2half(v[a]);
        }
    }
}

template <int RT, int RF>
static __device__ __forceinline__ void sb_back(const half * y, int64_t at, int64_t step, float (&o)[sb_axis<RT>::M][sb_axis<RF>::M]) {
    using AT = sb_axis<RT>;
    using AF = sb_axis<RF>;
    float m[AT::M][AF::N];
#pragma unroll
    for (int p = 0; p < AF::N; p++) {
        float d[AT::N], v[AT::M];
#pragma unroll
        for (int a = 0; a < AT::N; a++) {
            d[a] = __half2float(y[(a*AF::N + p)*step + at]);
        }
        AT::back(d, v);
#pragma unroll
        for (int i = 0; i < AT::M; i++) {
            m[i][p] = v[i];
        }
    }
#pragma unroll
    for (int i = 0; i < AT::M; i++) {
        AF::back(m[i], o[i]);
    }
}

// the first conv's output with its bias and the second snake
static __global__ void sb_mid_kernel(const half * y, const float * bias, const float * alpha, const float * beta, half * dst, const sb_strip s, const int C) {
    using A = sb_axis<3>;
    const int tile = blockIdx.x*32 + threadIdx.x, c = blockIdx.y*blockDim.y + threadIdx.y;
    if (tile >= s.n || c >= C) {
        return;
    }
    const int qt = (s.first + tile)/s.kf, qf = s.first + tile - qt*s.kf, f = qf*A::M;
    float     o[A::M][A::M];
    sb_back<3, 3>(y, (int64_t) c*s.n + tile, (int64_t) C*s.n, o);
    const float  b  = bias[c];
    const float4 al = *(const float4 *) (alpha + f), be = *(const float4 *) (beta + f);
#pragma unroll
    for (int i = 0; i < A::M; i++) {
        const int t = qt*A::M + i;
        if (t < s.T) {
            sb_four v;
            v.lo = __floats2half2_rn(sb_snake(o[i][0] + b, al.x, be.x), sb_snake(o[i][1] + b, al.y, be.y));
            v.hi = __floats2half2_rn(sb_snake(o[i][2] + b, al.z, be.z), sb_snake(o[i][3] + b, al.w, be.w));
            *(sb_four *) (dst + ((int64_t) c*s.T + t)*s.F + f) = v;
        }
    }
}

// the phases of the second conv woven together, plus the shortcut at the nearest input position and the bias
template <typename T, int RT, int RF>
static __global__ void sb_out_kernel(const half * y, const half * skip, const float * bias, T * dst, const sb_strip s, const int C, const int st, const int sf) {
    using AT = sb_axis<RT>;
    using AF = sb_axis<RF>;
    const int id = blockIdx.x*32 + threadIdx.x, tile = id/sf, b = id - tile*sf, k = blockIdx.y*blockDim.y + threadIdx.y;
    if (tile >= s.n || k*sf >= C) {
        return;
    }
    const int c = k/st, a = k - c*st, wide = s.F*sf, tall = s.T*st;
    const int qt = (s.first + tile)/s.kf, qf = s.first + tile - qt*s.kf;
    float     o[AT::M][AF::M];
    sb_back<RT, RF>(y, (int64_t) (k*sf + b)*s.n + tile, (int64_t) C*s.n, o);
#pragma unroll
    for (int i = 0; i < AT::M; i++) {
        const int t = (qt*AT::M + i)*st + a - (st > 1 ? st/2 : 0);
        if (t < 0 || t >= tall) {
            continue;
        }
#pragma unroll
        for (int j = 0; j < AF::M; j++) {
            const int f = (qf*AF::M + j)*sf + b - (sf > 1 ? sf/2 : 0);
            if (f >= 0 && f < wide) {
                dst[((int64_t) c*tall + t)*wide + f] = ggml_cuda_cast<T>(o[i][j] + __half2float(skip[((int64_t) c*s.T + t/st)*s.F + f/sf]) + bias[c]);
            }
        }
    }
}

static void sb_gemm(ggml_backend_cuda_context & ctx, const half * x, const half * w, half * y, int n, int in, int out, int points) {
    const float    one = 1.0f, zero = 0.0f;
    cublasHandle_t cublas = ctx.cublas_handle();
    CUBLAS_CHECK(cublasGemmStridedBatchedEx(cublas, CUBLAS_OP_N, CUBLAS_OP_N, n, out, in, &one, x, CUDA_R_16F, n, (long long) in*n, w, CUDA_R_16F, in, (long long) in*out,
        &zero, y, CUDA_R_16F, n, (long long) out*n, points, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

template <int RT, int RF>
static void sb_taps(const ggml_tensor * w, half * dst, cudaStream_t stream) {
    const int  C = (int) w->ne[2], O = (int) w->ne[3];
    const dim3 grid((C + 127)/128, O);
    if (w->type == GGML_TYPE_F16) {
        sb_taps_kernel<half, RT, RF><<<grid, 128, 0, stream>>>((const half *) w->data, dst, C, O);
    } else {
        sb_taps_kernel<float, RT, RF><<<grid, 128, 0, stream>>>((const float *) w->data, dst, C, O);
    }
}

struct sb_sizes {
    int kf, kt, rows, n;

    sb_sizes(int F, int T, int RF, int RT) {
        const int mf = RF == 3 ? 4 : 3, mt = RT == 3 ? 4 : 3;
        kf   = (F + 2 - RF + 1 + mf - 1)/mf;
        kt   = (T + 2 - RT + 1 + mt - 1)/mt;
        rows = std::min(kt, std::max(1, SB_TILES/kf));
        n    = rows*kf;
    }
};

struct sb_block {
    int           F, T, C, M, U, O, st, sf;
    const float * alpha, * beta, * mid_bias, * bias;
    half *        taps1, * taps2, * h, * skip, * x, * y;
};

template <typename T, int RT, int RF>
static void sb_run(ggml_backend_cuda_context & ctx, const sb_block & b, const half * src, const half * skip_w, T * dst) {
    cudaStream_t stream = ctx.stream();
    sb_gemm(ctx, src, skip_w, b.skip, b.F*b.T, b.C, b.O, 1);
    const sb_sizes one(b.F, b.T, 3, 3), two(b.F, b.T, RF, RT);
    const dim3     block(32, 8);
    for (int r = 0; r < one.kt; r += one.rows) {
        const sb_strip s = { b.F, b.T, one.kf, r*one.kf, std::min(one.rows, one.kt - r)*one.kf };
        sb_data_kernel<3, 3, true><<<dim3((s.n + 31)/32, (b.C + 7)/8), block, 0, stream>>>(src, b.alpha, b.beta, b.x, s, b.C);
        sb_gemm(ctx, b.x, b.taps1, b.y, s.n, b.C, b.M, 36);
        sb_mid_kernel<<<dim3((s.n + 31)/32, (b.M + 7)/8), block, 0, stream>>>(b.y, b.mid_bias, b.alpha, b.beta, b.h, s, b.M);
    }
    for (int r = 0; r < two.kt; r += two.rows) {
        const sb_strip s = { b.F, b.T, two.kf, r*two.kf, std::min(two.rows, two.kt - r)*two.kf };
        sb_data_kernel<RT, RF, false><<<dim3((s.n + 31)/32, (b.M + 7)/8), block, 0, stream>>>(b.h, nullptr, nullptr, b.x, s, b.M);
        sb_gemm(ctx, b.x, b.taps2, b.y, s.n, b.M, b.U, sb_axis<RT>::N*sb_axis<RF>::N);
        sb_out_kernel<T, RT, RF><<<dim3((s.n*b.sf + 31)/32, (b.U/b.sf + 7)/8), block, 0, stream>>>(b.y, b.skip, b.bias, dst, s, b.U, b.st, b.sf);
    }
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_op_snake_block(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * x = dst->src[0], * w1 = dst->src[3], * w2 = dst->src[5], * ws = dst->src[6];
    cudaStream_t        stream = ctx.stream();
    const int           RF = (int) w2->ne[0], RT = (int) w2->ne[1];
    sb_block            b;
    b.F  = (int) x->ne[0];
    b.T  = (int) x->ne[1];
    b.C  = (int) x->ne[2];
    b.M  = (int) w1->ne[3];
    b.U  = (int) w2->ne[3];
    b.O  = (int) ws->ne[3];
    b.sf = ggml_get_op_params_i32(dst, 0);
    b.st = ggml_get_op_params_i32(dst, 1);
    b.alpha    = (const float *) dst->src[1]->data;
    b.beta     = (const float *) dst->src[2]->data;
    b.mid_bias = (const float *) dst->src[4]->data;
    b.bias     = (const float *) dst->src[7]->data;

    const sb_sizes one(b.F, b.T, 3, 3), two(b.F, b.T, RF, RT);
    const int64_t  P = (int64_t) b.F*b.T, n1 = 36, n2 = (RT == 3 ? 6 : 4)*(RF == 3 ? 6 : 4);
    const int64_t  sizes[] = {
        n1*b.C*b.M, n2*b.M*b.U, P*b.M, P*b.O,
        std::max(n1*b.C*one.n, n2*b.M*two.n), std::max(n1*b.M*one.n, n2*b.U*two.n),
        ws->type == GGML_TYPE_F16 ? 0 : ggml_nelements(ws),
    };
    int64_t total = 0;
    for (int64_t s : sizes) {
        total += GGML_PAD(s, 128);
    }
    ggml_cuda_pool_alloc<half> mem(ctx.pool(), total);
    half * at[7];
    at[0] = mem.get();
    for (int i = 1; i < 7; i++) {
        at[i] = at[i - 1] + GGML_PAD(sizes[i - 1], 128);
    }
    b.taps1 = at[0];
    b.taps2 = at[1];
    b.h     = at[2];
    b.skip  = at[3];
    b.x     = at[4];
    b.y     = at[5];

    const half * skip_w = (const half *) ws->data;
    if (ws->type != GGML_TYPE_F16) {
        ggml_get_to_fp16_cuda(ws->type)(ws->data, at[6], ggml_nelements(ws), stream);
        skip_w = at[6];
    }
    sb_taps<3, 3>(w1, b.taps1, stream);
    if (RT == 3 && RF == 3) {
        sb_taps<3, 3>(w2, b.taps2, stream);
    } else if (RT == 3) {
        sb_taps<3, 2>(w2, b.taps2, stream);
    } else {
        sb_taps<2, 2>(w2, b.taps2, stream);
    }
    for (int64_t i = 0; i < x->ne[3]; i++) {
        const half * src = (const half *) ((const char *) x->data + i*x->nb[3]);
        char *       out = (char *) dst->data + i*dst->nb[3];
        auto go = [&](auto * to) {
            using T = std::remove_pointer_t<decltype(to)>;
            if (RT == 3 && RF == 3) {
                sb_run<T, 3, 3>(ctx, b, src, skip_w, to);
            } else if (RT == 3) {
                sb_run<T, 3, 2>(ctx, b, src, skip_w, to);
            } else {
                sb_run<T, 2, 2>(ctx, b, src, skip_w, to);
            }
        };
        if (dst->type == GGML_TYPE_F16) {
            go((half *) out);
        } else {
            go((float *) out);
        }
    }
}
