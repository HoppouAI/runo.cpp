#pragma once
// kernels of the axial block op, int8 matmuls and attention for heads of 64, needs ampere or newer
#include <cstdint>
#include <cuda_fp16.h>

static constexpr int   AX_COLS = 128;
static constexpr int   AX_HEAD = 64;
static constexpr float AX_ZERO = 0.17f;

// where the rows of a slice sit in x, row t is step t % S of sequence t / S
struct ax_map {
    int     S;
    int64_t step, seq;
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define AX_BODY(...) __VA_ARGS__
#else
#define AX_BODY(...)
#endif

static __device__ __forceinline__ uint32_t ax_smem(const void * p) {
    uint64_t r;
    asm("cvta.to.shared.u64 %0, %1;" : "=l"(r) : "l"(p));
    return (uint32_t) r;
}

static __device__ __forceinline__ void ax_cp16(uint32_t dst, const void * src) {
    AX_BODY(asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src));)
}

static __device__ __forceinline__ void ax_commit() {
    AX_BODY(asm volatile("cp.async.commit_group;");)
}

static __device__ __forceinline__ void ax_wait() {
    AX_BODY(asm volatile("cp.async.wait_group 0;");)
}

template <bool trans = false> static __device__ __forceinline__ void ax_ldm4(int * x, uint32_t p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (trans) {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];" : "=r"(x[0]), "=r"(x[1]), "=r"(x[2]), "=r"(x[3]) : "r"(p));
    } else {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];" : "=r"(x[0]), "=r"(x[1]), "=r"(x[2]), "=r"(x[3]) : "r"(p));
    }
#endif
}

template <bool u8> static __device__ __forceinline__ void ax_mma8(int * c, const int * a, const int * b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (u8) {
        asm("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
            : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
    } else {
        asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
            : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
    }
#endif
}

static __device__ __forceinline__ void ax_mma16(int * c, const int * a, const int * b) {
    AX_BODY(asm("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};"
            : "+r"(c[0]), "+r"(c[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));)
}

// same with sums in full precision, half the speed
static __device__ __forceinline__ void ax_mma16(float * c, const int * a, const int * b) {
    AX_BODY(asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));)
}

static __device__ __forceinline__ float4 ax_scale(const float4 a, const float4 b, const float s) {
    return make_float4(a.x*b.x*s, a.y*b.y*s, a.z*b.z*s, a.w*b.w*s);
}

enum { AX_ROW_GATE = 1, AX_ROW_FINAL = 2, AX_ROW_ADD = 4 };

// one warp per row: x += add, rms norm times mul, then back into x, or out as f16 plus the gates, or turned by a hadamard and out as int8
template <int G, int mode>
static __global__ void ax_row_kernel(float * x, const ax_map map, const half * add, const float * __restrict__ mul, void * out, float * scale,
        const float * __restrict__ gate_w, const float * __restrict__ gate_b, float * gate, const int heads, const int rows) {
    const int row = blockIdx.x*(blockDim.x/32) + threadIdx.x/32, lane = threadIdx.x % 32, K = G*128;
    if (row >= rows) {
        return;
    }
    const int q  = row/map.S;
    float4 *  xr = (float4 *) (x + ((row - q*map.S)*map.step + q*map.seq)*K);
    float4    v[G];
    float     sum = 0.0f;
#pragma unroll
    for (int i = 0; i < G; i++) {
        v[i] = xr[i*32 + lane];
        if (add) {
            const half2 * h = (const half2 *) (add + (int64_t) row*K) + 2*(i*32 + lane);
            const float2  a = __half22float2(h[0]), b = __half22float2(h[1]);
            v[i] = make_float4(v[i].x + a.x, v[i].y + a.y, v[i].z + b.x, v[i].w + b.y);
            if (!(mode & AX_ROW_FINAL)) {
                xr[i*32 + lane] = v[i];
            }
        }
        sum += v[i].x*v[i].x + v[i].y*v[i].y + v[i].z*v[i].z + v[i].w*v[i].w;
    }
    if (mode & AX_ROW_ADD) {
        return;
    }
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) {
        sum += __shfl_xor_sync(0xFFFFFFFF, sum, s);
    }
    const float r =rsqrtf(sum/K + 1e-24f);
#pragma unroll
    for (int i = 0; i < G; i++) {
        v[i] = ax_scale(v[i], ((const float4 *) mul)[i*32 + lane], r);
        if (mode & AX_ROW_FINAL) {
            xr[i*32 + lane] = v[i];
        }
    }
    if (mode & AX_ROW_FINAL) {
        return;
    }
    if (mode & AX_ROW_GATE) {
        for (int h = 0; h < heads; h++) {
            const float4 * w = (const float4 *) (gate_w + h*K);
            float          d = 0.0f;
#pragma unroll
            for (int i = 0; i < G; i++) {
                const float4 a = w[i*32 + lane];
                d += v[i].x*a.x + v[i].y*a.y + v[i].z*a.z + v[i].w*a.w;
            }
#pragma unroll
            for (int s = 16; s > 0; s >>= 1) {
                d += __shfl_xor_sync(0xFFFFFFFF, d, s);
            }
            if (lane == 0) {
                gate[(int64_t) row*heads + h] = 1.0f/(1.0f + expf(-(d + gate_b[h])));
            }
        }
        half2 * o = (half2 *) out + (int64_t) row*(K/2);
#pragma unroll
        for (int i = 0; i < G; i++) {
            __align__(8) const half2 h[2] = { __float22half2_rn(make_float2(v[i].x, v[i].y)), __float22half2_rn(make_float2(v[i].z, v[i].w)) };
            *(uint2 *) (o + 2*(i*32 + lane)) = *(const uint2 *) h;
        }
        return;
    }
    float top = 0.0f;
#pragma unroll
    for (int i = 0; i < G; i++) {
        float4 a = v[i];
        a = make_float4(a.x + a.y, a.x - a.y, a.z + a.w, a.z - a.w);
        a = make_float4(a.x + a.z, a.y + a.w, a.x - a.z, a.y - a.w);
#pragma unroll
        for (int s = 1; s < 32; s <<= 1) {
            const float g = lane & s ? -1.0f : 1.0f;
            a.x = __shfl_xor_sync(0xFFFFFFFF, a.x, s) + g*a.x;
            a.y = __shfl_xor_sync(0xFFFFFFFF, a.y, s) + g*a.y;
            a.z = __shfl_xor_sync(0xFFFFFFFF, a.z, s) + g*a.z;
            a.w = __shfl_xor_sync(0xFFFFFFFF, a.w, s) + g*a.w;
        }
        v[i] = a;
        top  = fmaxf(top, fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w))));
    }
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) {
        top = fmaxf(top, __shfl_xor_sync(0xFFFFFFFF, top, s));
    }
    const float f = top > 0.0f ? 127.0f/top : 0.0f;
    if (lane == 0) {
        scale[row] = top/127.0f;
    }
    uchar4 * o = (uchar4 *) out + (int64_t) row*(K/4);
#pragma unroll
    for (int i = 0; i < G; i++) {
        o[i*32 + lane] = make_uchar4((int8_t) __float2int_rn(v[i].x*f), (int8_t) __float2int_rn(v[i].y*f), (int8_t) __float2int_rn(v[i].z*f), (int8_t) __float2int_rn(v[i].w*f));
    }
}

// 16 byte piece u of a 64 byte row, turned by the row so the rows of a load never share a bank
static __device__ __forceinline__ int ax_off(int row, int u) {
    return row*64 + ((u ^ ((row >> 1) & 3)) << 4);
}

enum ax_kind { AX_S8, AX_U8, AX_F16 };

// WM x 2 warps, MT*16 tokens by 64 weight rows each, K is the bytes of a row, step(k) runs after every 64 of them
template <ax_kind kind, int WM, int MT, int N, typename Step>
static __device__ __forceinline__ void ax_core(const char * X, const char * W, const int n0, const int n_tok, const int m0, const int K, char * smem, int (&acc)[N], Step step) {
    constexpr int  TH = WM*64, TM = MT*16*WM, abytes = TM*64, bbytes = AX_COLS*64, stage = abytes + bbytes, regs = kind == AX_F16 ? 2 : 4;
    static_assert(N == MT*8*regs, "bad accumulator");
    const int      t = threadIdx.x, lane = t % 32, warp = t/32, wm = warp % WM, wn = warp/WM, steps = K/64;
    const uint32_t s0 = ax_smem(smem);
    auto load = [&](int st) {
        const int at = (st % 2)*stage;
#pragma unroll
        for (int i = t; i < abytes/16; i += TH) {
            const int row = i >> 2, u = i & 3, tok = n0 + row;
            if (tok < n_tok) {
                ax_cp16(s0 + at + ax_off(row, u), X + (int64_t) tok*K + st*64 + u*16);
            } else {
                *(uint4 *) (smem + at + ax_off(row, u)) = make_uint4(0, 0, 0, 0);
            }
        }
#pragma unroll
        for (int i = t; i < bbytes/16; i += TH) {
            const int row = i >> 2, u = i & 3;
            ax_cp16(s0 + at + abytes + ax_off(row, u), W + (int64_t) (m0 + row)*K + st*64 + u*16);
        }
        ax_commit();
    };
    load(0);
    for (int st = 0; st < steps; st++) {
        ax_wait();
        __syncthreads();
        if (st + 1 < steps) {
            load(st + 1);
        }
        const uint32_t a = s0 + (st % 2)*stage, b = a + abytes;
#pragma unroll
        for (int h = 0; h < 2; h++) {
            int A[MT][4], B[4][4];
#pragma unroll
            for (int i = 0; i < MT; i++) {
                ax_ldm4(A[i], a + ax_off((wm*MT + i)*16 + lane % 16, h*2 + lane/16));
            }
#pragma unroll
            for (int j = 0; j < 4; j++) {
                ax_ldm4(B[j], b + ax_off((wn*4 + j)*16 + (lane/16)*8 + lane % 8, h*2 + (lane/8) % 2));
            }
#pragma unroll
            for (int i = 0; i < MT; i++) {
#pragma unroll
                for (int j = 0; j < 8; j++) {
                    if constexpr (kind == AX_F16) {
                        ax_mma16(acc + (i*8 + j)*regs, A[i], B[j/2] + (j % 2)*2);
                    } else {
                        ax_mma8<kind == AX_U8>(acc + (i*8 + j)*regs, A[i], B[j/2] + (j % 2)*2);
                    }
                }
            }
        }
        step(st);
    }
    __syncthreads();
}

// token and first weight row of value pair p of tile (i, j)
#define AX_ROW(i, p) ((wm*MT + (i))*16 + (p)*8 + lane/4)
#define AX_COL(j)    (wn*64 + (j)*8 + (lane % 4)*2)

static __device__ __forceinline__ float ax_gelu(const float x) {
    return 0.5f*x*(1.0f + erff(x*0.70710678118654752440084436210484f));
}

// halves gathered in shared memory go out 16 bytes at a time
static __device__ __forceinline__ int ax_half_at(int row, int col) {
    return row*256 + ((col*2 + (row & 7)*16) & 255);
}

static __device__ __forceinline__ void ax_flush_half(const char * smem, half * out, const int n0, const int n, const int M, const int m0, const int TM, const int TH) {
    for (int i = threadIdx.x; i < TM*16; i += TH) {
        const int row = i >> 4, u = i & 15;
        if (n0 + row < n) {
            ((uint4 *) (out + (int64_t) (n0 + row)*M + m0))[u] = *(const uint4 *) (smem + ax_half_at(row, u*8));
        }
    }
}

// q, k and v of all heads in one go, the first turn_cols columns (q and k) get their rotary turn on the way out
template <int WM, int MT>
static __global__ void ax_qkv_kernel(const half * X, const half * W, const float * __restrict__ turn, half * out, const int turn_cols, const int S, const int K, const int M, const int n) {
    constexpr int TM = WM*MT*16, TH = WM*64;
    extern __shared__ __align__(16) char smem[];
    const int lane = threadIdx.x % 32, warp = threadIdx.x/32, wm = warp % WM, wn = warp/WM, m0 = blockIdx.x*AX_COLS, n0 = blockIdx.y*TM;
    int       acc[MT*8*2] = {};
    // the attention is touchy about these, so no int8 here
    ax_core<AX_F16, WM, MT>((const char *) X, (const char *) W, n0, n, m0, K*2, smem, acc, [](int) {});
    const bool turned = m0 < turn_cols;
#pragma unroll
    for (int i = 0; i < MT; i++) {
#pragma unroll
        for (int p = 0; p < 2; p++) {
            const int      row = AX_ROW(i, p);
            const float2 * tr = (const float2 *) turn + ((n0 + row) % S)*(AX_HEAD/2);
#pragma unroll
            for (int j = 0; j < 8; j++) {
                const int col = AX_COL(j);
                half2     v = *(half2 *) &acc[(i*8 + j)*2 + p];
                if (turned) {
                    const float2 a = tr[(col % AX_HEAD)/2], f = __half22float2(v);
                    v = __float22half2_rn(make_float2(f.x*a.x - f.y*a.y, f.x*a.y + f.y*a.x));
                }
                *(half2 *) (smem + ax_half_at(row, col)) = v;
            }
        }
    }
    __syncthreads();
    ax_flush_half(smem, out, n0, n, M, m0, TM, TH);
}

// first half of the feed forward: matmul, bias, gelu, back to 8 bits with one scale per token and 128 columns
template <int WM, int MT>
static __global__ void ax_up_kernel(const int8_t * X, const float * __restrict__ xscale, const int8_t * W, const float * __restrict__ wscale, const float * __restrict__ bias,
        uint8_t * out, float * oscale, const int K, const int M, const int n) {
    constexpr int TM = WM*MT*16, TH = WM*64;
    extern __shared__ __align__(16) char smem[];
    const int lane = threadIdx.x % 32, warp = threadIdx.x/32, wm = warp % WM, wn = warp/WM, m0 = blockIdx.x*AX_COLS, n0 = blockIdx.y*TM;
    int       acc[MT*8*4] = {};
    ax_core<AX_S8, WM, MT>((const char *) X, (const char *) W, n0, n, m0, K, smem, acc, [](int) {});
    float   top[MT][2], xs[MT][2];
    float * v = (float *) acc;
#pragma unroll
    for (int i = 0; i < MT; i++) {
#pragma unroll
        for (int p = 0; p < 2; p++) {
            const int tok = n0 + AX_ROW(i, p);
            top[i][p] = 0.0f;
            xs[i][p]  = tok < n ? xscale[tok] : 0.0f;
        }
    }
#pragma unroll
    for (int j = 0; j < 8; j++) {
        const float2 ws = *(const float2 *) (wscale + m0 + AX_COL(j)), b = *(const float2 *) (bias + m0 + AX_COL(j));
#pragma unroll
        for (int i = 0; i < MT; i++) {
#pragma unroll
            for (int p = 0; p < 2; p++) {
                const int o = (i*8 + j)*4 + p*2;
                v[o]      = ax_gelu(acc[o]*(xs[i][p]*ws.x) + b.x);
                v[o + 1]  = ax_gelu(acc[o + 1]*(xs[i][p]*ws.y) + b.y);
                top[i][p] = fmaxf(top[i][p], fmaxf(v[o], v[o + 1]));
            }
        }
    }
    // two warps hold the halves of a token's 128 columns
    float * st = (float *) (smem + TM*AX_COLS);
#pragma unroll
    for (int i = 0; i < MT; i++) {
#pragma unroll
        for (int p = 0; p < 2; p++) {
            top[i][p] = fmaxf(top[i][p], __shfl_xor_sync(0xFFFFFFFF, top[i][p], 1));
            top[i][p] = fmaxf(top[i][p], __shfl_xor_sync(0xFFFFFFFF, top[i][p], 2));
            if (lane % 4 == 0) {
                st[wn*TM + AX_ROW(i, p)] = top[i][p];
            }
        }
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < MT; i++) {
#pragma unroll
        for (int p = 0; p < 2; p++) {
            const int   row = AX_ROW(i, p);
            const float s = (fmaxf(top[i][p], st[(1 - wn)*TM + row]) + AX_ZERO)/255.0f, f = 1.0f/s;
            if (lane % 4 == 0 && wn == 0 && n0 + row < n) {
                oscale[(int64_t) (n0 + row)*(M/AX_COLS) + blockIdx.x] = s;
            }
#pragma unroll
            for (int j = 0; j < 8; j++) {
                const int o = (i*8 + j)*4 + p*2;
                const int a = __float2int_rn(fmaxf((v[o] + AX_ZERO)*f, 0.0f)), b = __float2int_rn(fmaxf((v[o + 1] + AX_ZERO)*f, 0.0f));
                *(uint16_t *) (smem + row*AX_COLS + ((AX_COL(j) + (row & 7)*16) & 127)) = (uint16_t) (a | b << 8);
            }
        }
    }
    __syncthreads();
#pragma unroll
    for (int i = threadIdx.x; i < TM*8; i += TH) {
        const int row = i >> 3, u = i & 7;
        if (n0 + row < n) {
            ((uint4 *) (out + (int64_t) (n0 + row)*M + m0))[u] = *(const uint4 *) (smem + row*AX_COLS + ((u*16 + (row & 7)*16) & 127));
        }
    }
}

// second half: every 128 inputs have their own scale, the bias already carries the zero point
template <int WM, int MT>
static __global__ void ax_down_kernel(const uint8_t * X, const float * __restrict__ xscale, const int8_t * W, const float * __restrict__ wscale, const float * __restrict__ bias,
        half * out, const int K, const int M, const int n) {
    constexpr int TM = WM*MT*16, TH = WM*64;
    extern __shared__ __align__(16) char smem[];
    const int lane = threadIdx.x % 32, warp = threadIdx.x/32, wm = warp % WM, wn = warp/WM, m0 = blockIdx.x*AX_COLS, n0 = blockIdx.y*TM;
    int       acc[MT*8*4] = {};
    float     sum[MT*8*4] = {};
    ax_core<AX_U8, WM, MT>((const char *) X, (const char *) W, n0, n, m0, K, smem, acc, [&](int st) {
        if (st % 2 == 0) {
            return;
        }
#pragma unroll
        for (int i = 0; i < MT; i++) {
#pragma unroll
            for (int p = 0; p < 2; p++) {
                const int   tok = n0 + AX_ROW(i, p);
                const float s   = tok < n ? xscale[(int64_t) tok*(K/AX_COLS) + st/2] : 0.0f;
#pragma unroll
                for (int j = 0; j < 8; j++) {
                    const int o = (i*8 + j)*4 + p*2;
                    sum[o] += s*acc[o];
                    sum[o + 1] += s*acc[o + 1];
                    acc[o] = acc[o + 1] = 0;
                }
            }
        }
    });
#pragma unroll
    for (int j = 0; j < 8; j++) {
        const float2 ws = *(const float2 *) (wscale + m0 + AX_COL(j)), b = *(const float2 *) (bias + m0 + AX_COL(j));
#pragma unroll
        for (int i = 0; i < MT; i++) {
#pragma unroll
            for (int p = 0; p < 2; p++) {
                const int o = (i*8 + j)*4 + p*2;
                *(half2 *) (smem + ax_half_at(AX_ROW(i, p), AX_COL(j))) = __float22half2_rn(make_float2(sum[o]*ws.x + b.x, sum[o + 1]*ws.y + b.y));
            }
        }
    }
    __syncthreads();
    ax_flush_half(smem, out, n0, n, M, m0, TM, TH);
}

// first and last key any of 32 queries next to each other can see
static __global__ void ax_window_range(const char * __restrict__ M, int2 * out, const int n_q, const int n_kv, const int64_t m1, const int64_t m2) {
    const int g = blockIdx.x, h = blockIdx.y, lane = threadIdx.x;
    if (g*32 + lane >= n_q) {
        return;
    }
    const half * m = (const half *) (M + h*m2 + (g*32 + lane)*m1);
    extern __shared__ __align__(16) char smem[];
    int2 * seen = (int2 *) smem;
    int first = n_kv, last = 0;
    for (int j = 0; j < n_kv; j++) {
        if (__half2float(m[j]) != -INFINITY) {
            first = min(first, j);
            last  = j + 1;
        }
    }
    seen[lane] = make_int2(first, last);
    __syncthreads();
    if (lane == 0) {
        for (int i = 1; i < 32 && g*32 + i < n_q; i++) {
            first = min(first, seen[i].x);
            last  = max(last, seen[i].y);
        }
        out[h*gridDim.x + g] = make_int2(first & ~1, last);
    }
}

// attention for heads of up to 32 where a mask only leaves a window open, 32 queries against 64 keys at a time
template <int D>
static __global__ void ax_window_kernel(const char * __restrict__ Q, const char * __restrict__ K, const char * __restrict__ V, const char * __restrict__ M, const int2 * __restrict__ range,
        float * __restrict__ dst, const int n_q, const int n_kv, const int n_head, const int64_t q1, const int64_t q2, const int64_t q3, const int64_t k1, const int64_t k2, const int64_t k3,
        const int64_t v1, const int64_t v2, const int64_t v3, const int64_t m1, const int64_t m2, const int m_head, const float scale) {
    constexpr int KV = 64, units = D/8, steps = (D + 15)/16, stage = 2*KV*64;
    extern __shared__ __align__(16) char smem[];
    const int      t = threadIdx.x, lane = t % 32, warp = t/32, q0 = blockIdx.x*32, h = blockIdx.y, z = blockIdx.z;
    const uint32_t s0 = ax_smem(smem);
    const char *   Kh = K + z*k3 + h*k2, * Vh = V + z*v3 + h*v2, * Mh = M + (h % m_head)*m2;
    const int2     r = range[(h % m_head)*gridDim.x + blockIdx.x];

    int A[steps][4];
    for (int i = t; i < 32*32; i += 64) {
        const int   row = i >> 5, d = i & 31;
        const float v = d < D && q0 + row < n_q ? ((const float *) (Q + z*q3 + h*q2 + (q0 + row)*q1))[d]*scale : 0.0f;
        ((half *) (smem + ax_off(row, d/8)))[d % 8] = __float2half(v);
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < steps; k++) {
        ax_ldm4(A[k], s0 + ax_off(warp*16 + lane % 16, 2*k + lane/16));
    }
    __syncthreads();

    auto load = [&](int c) {
        const uint32_t at = s0 + (c % 2)*stage;
#pragma unroll
        for (int i = t; i < KV*4; i += 64) {
            const int row = i >> 2, u = i & 3, kv = r.x + c*KV + row;
            if (kv < r.y && u < units) {
                ax_cp16(at + ax_off(row, u), Kh + kv*k1 + u*16);
                ax_cp16(at + KV*64 + ax_off(row, u), Vh + kv*v1 + u*16);
            } else {
                *(uint4 *) (smem + (c % 2)*stage + ax_off(row, u)) = make_uint4(0, 0, 0, 0);
                *(uint4 *) (smem + (c % 2)*stage + KV*64 + ax_off(row, u)) = make_uint4(0, 0, 0, 0);
            }
        }
        ax_commit();
    };

    int       O[units][2] = {};
    float     top[2] = { -INFINITY, -INFINITY }, sum[2] = { 0.0f, 0.0f };
    const int chunks = r.y > r.x ? (r.y - r.x + KV - 1)/KV : 0;
    if (chunks) {
        load(0);
    }
    for (int c = 0; c < chunks; c++) {
        ax_wait();
        __syncthreads();
        if (c + 1 < chunks) {
            load(c + 1);
        }
        const uint32_t k0 = s0 + (c % 2)*stage, v0 = k0 + KV*64;
        int            P[8][2];
        float          C[8][4] = {};
#pragma unroll
        for (int j = 0; j < 4; j++) {
#pragma unroll
            for (int k = 0; k < steps; k++) {
                int B[4];
                ax_ldm4(B, k0 + ax_off(j*16 + (lane/16)*8 + lane % 8, 2*k + (lane/8) % 2));
                ax_mma16(C[2*j], A[k], B);
                ax_mma16(C[2*j + 1], A[k], B + 2);
            }
        }
#pragma unroll
        for (int w = 0; w < 2; w++) {
            const int    qi = q0 + warp*16 + w*8 + lane/4, k = r.x + c*KV + 2*(lane % 4);
            const half * m  = (const half *) (Mh + (qi < n_q ? qi : 0)*m1);
            float2       f[8];
            float        now = top[w];
#pragma unroll
            for (int j = 0; j < 8; j++) {
                f[j] = make_float2(-INFINITY, -INFINITY);
                if (k + j*8 < r.y) {
                    f[j].x = C[j][2*w] + __half2float(m[k + j*8]);
                    f[j].y = k + j*8 + 1 < r.y ? C[j][2*w + 1] +__half2float(m[k + j*8 + 1]) : -INFINITY;
                }
                now = fmaxf(now, fmaxf(f[j].x, f[j].y));
            }
            now = fmaxf(now, __shfl_xor_sync(0xFFFFFFFF, now, 1));
            now = fmaxf(now, __shfl_xor_sync(0xFFFFFFFF, now, 2));
            const float old = top[w] == -INFINITY ? 0.0f : expf(top[w] - now);
            sum[w] *= old;
            top[w] = now;
            const half2 o2 = __float2half2_rn(old);
#pragma unroll
            for (int j = 0; j < units; j++) {
                *(half2 *) &O[j][w] = *(half2 *) &O[j][w]*o2;
            }
#pragma unroll
            for (int j = 0; j < 8; j++) {
                const float2 e = make_float2(f[j].x == -INFINITY ? 0.0f : expf(f[j].x - now), f[j].y == -INFINITY ? 0.0f : expf(f[j].y - now));
                sum[w] += e.x + e.y;
                *(half2 *) &P[j][w] = __float22half2_rn(e);
            }
        }
#pragma unroll
        for (int k = 0; k < 4; k++) {
            const int a[4] = { P[2*k][0], P[2*k][1], P[2*k + 1][0], P[2*k + 1][1] };
#pragma unroll
            for (int j = 0; j < steps; j++) {
                int B[4];
                ax_ldm4<true>(B, v0 + ax_off(k*16 + ((lane/8) % 2)*8 + lane % 8, 2*j + lane/16));
                ax_mma16(O[2*j], a, B);
                if (2*j + 1 < units) {
                    ax_mma16(O[2*j + 1 < units ? 2*j + 1 : 0], a, B + 2);
                }
            }
        }
    }
    __syncthreads();
#pragma unroll
    for (int w = 0; w < 2; w++) {
        sum[w] += __shfl_xor_sync(0xFFFFFFFF, sum[w], 1);
        sum[w] += __shfl_xor_sync(0xFFFFFFFF, sum[w], 2);
        const int   qi = q0 + warp*16 + w*8 + lane/4;
        const float d  = sum[w] > 0.0f ? 1.0f/sum[w] : 0.0f;
        if (qi < n_q) {
            float * o = dst + (((int64_t) z*n_q + qi)*n_head + h)*D + 2*(lane % 4);
#pragma unroll
            for (int j = 0; j < units; j++) {
                const float2 v = __half22float2(*(const half2 *) &O[j][w]);
                *(float2 *) (o + j*8) = make_float2(v.x*d, v.y*d);
            }
        }
    }
}

static __device__ __forceinline__ int ax_off16(int row, int u) {
    return row*128 + ((u ^ (row & 7)) << 4);
}

// WQ warps of 16 queries against 64 keys at a time, the gate and the gain of the values go in at the end
template <int WQ, bool masked>
static __global__ void ax_attn_kernel(const half * __restrict__ qkv, const half * __restrict__ mask, const float * __restrict__ gain, const float * __restrict__ gate,
        half * out, const int S, const int H) {
    constexpr int KV = 64, TQ = WQ*16, stage = 2*KV*128;
    extern __shared__ __align__(16) char smem[];
    const int      t = threadIdx.x, lane = t % 32, warp = t/32, q0 = blockIdx.x*TQ, h = blockIdx.y, inner = H*AX_HEAD;
    const int64_t  first = (int64_t) blockIdx.z*S;
    const uint32_t s0 = ax_smem(smem);
    const half *   Q = qkv + first*3*inner + h*AX_HEAD, * K = Q + inner, * V = K + inner;

    int A[4][4];
    {
        half2 * s = (half2 *) smem;
#pragma unroll
        for (int i = t; i < TQ*8; i += WQ*32) {
            const int row = i >> 3, u = i & 7;
            half2     v[4] = {};
            if (q0 + row < S) {
                *(uint4 *) v = *((const uint4 *) (Q + (int64_t) (q0 + row)*3*inner) + u);
            }
#pragma unroll
            for (int c = 0; c < 4; c++) {
                s[ax_off16(row, u)/4 + c] = v[c]*__float2half2_rn(0.125f);
            }
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < 4; k++) {
            ax_ldm4(A[k], s0 + ax_off16(warp*16 + lane % 16, 2*k + lane/16));
        }
        __syncthreads();
    }

    auto load = [&](int c) {
        const uint32_t at = s0 + (c % 2)*stage;
#pragma unroll
        for (int i = t; i < KV*8; i += WQ*32) {
            const int row = i >> 3, u = i & 7, kv = c*KV + row;
            if (kv < S) {
                ax_cp16(at + ax_off16(row, u), K + (int64_t) kv*3*inner + u*8);
                ax_cp16(at + KV*128 + ax_off16(row, u), V + (int64_t) kv*3*inner + u*8);
            } else {
                *(uint4 *) (smem + (c % 2)*stage + ax_off16(row, u)) = make_uint4(0, 0, 0, 0);
                *(uint4 *) (smem + (c % 2)*stage + KV*128 + ax_off16(row, u)) = make_uint4(0, 0, 0, 0);
            }
        }
        ax_commit();
    };

    int       O[8][2] = {};
    float     top[2] = { -INFINITY, -INFINITY }, sum[2] = { 0.0f, 0.0f };
    const int chunks = (S + KV - 1)/KV;
    load(0);
    for (int c = 0; c < chunks; c++) {
        ax_wait();
        __syncthreads();
        if (c + 1 < chunks) {
            load(c + 1);
        }
        const uint32_t k0 = s0 + (c % 2)*stage, v0 = k0 + KV*128;
        int            P[8][2];
        float          C[8][4] = {};
#pragma unroll
        for (int j = 0; j < 4; j++) {
#pragma unroll
            for (int k = 0; k < 4; k++) {
                int B[4];
                ax_ldm4(B, k0 + ax_off16(j*16 + (lane/16)*8 + lane % 8, 2*k + (lane/8) % 2));
                ax_mma16(C[2*j], A[k], B);
                ax_mma16(C[2*j + 1], A[k], B + 2);
            }
        }
        float2 f[8][2];
        float  now[2] = { top[0], top[1] };
        const int left = S - c*KV - 2*(lane % 4);
#pragma unroll
        for (int r = 0; r < 2; r++) {
            const half2 * m = nullptr;
            if constexpr (masked) {
                const int qi = q0 + warp*16 + r*8 + lane/4;
                m = (const half2 *) (mask + ((int64_t) h*S + (qi < S ? qi : 0))*S + c*KV) + lane % 4;
            }
#pragma unroll
            for (int j = 0; j < 8; j++) {
                float2 s = make_float2(C[j][2*r], C[j][2*r + 1]);
                if constexpr (masked) {
                    if (j*8 < left) {
                        const float2 b = __half22float2(m[j*4]);
                        s.x += b.x;
                        s.y += b.y;
                    }
                }
                s.x = j*8 < left ? s.x : -INFINITY;
                s.y = j*8 + 1 < left ? s.y : -INFINITY;
                now[r]  = fmaxf(now[r], fmaxf(s.x, s.y));
                f[j][r] = s;
            }
            now[r] = fmaxf(now[r], __shfl_xor_sync(0xFFFFFFFF, now[r], 1));
            now[r] = fmaxf(now[r], __shfl_xor_sync(0xFFFFFFFF, now[r], 2));
            const float old = expf(top[r] - now[r]);
            sum[r] *= old;
            top[r]  = now[r];
            const half2 o2 = __float2half2_rn(old);
#pragma unroll
            for (int j = 0; j < 8; j++) {
                *(half2 *) &O[j][r] = *(half2 *) &O[j][r]*o2;
                const float2 e = make_float2(expf(f[j][r].x - now[r]), expf(f[j][r].y - now[r]));
                sum[r] += e.x + e.y;
                *(half2 *) &P[j][r] = __float22half2_rn(e);
            }
        }
#pragma unroll
        for (int k = 0; k < 4; k++) {
            const int a[4] = { P[2*k][0], P[2*k][1], P[2*k + 1][0], P[2*k + 1][1] };
#pragma unroll
            for (int j = 0; j < 4; j++) {
                int B[4];
                ax_ldm4<true>(B, v0 + ax_off16(k*16 + ((lane/8) % 2)*8 + lane % 8, 2*j + lane/16));
                ax_mma16(O[2*j], a, B);
                ax_mma16(O[2*j + 1], a, B + 2);
            }
        }
    }
    __syncthreads();
#pragma unroll
    for (int r = 0; r < 2; r++) {
        sum[r] += __shfl_xor_sync(0xFFFFFFFF, sum[r], 1);
        sum[r] += __shfl_xor_sync(0xFFFFFFFF, sum[r], 2);
        const int   row = warp*16 + r*8 + lane/4;
        const float d   = 1.0f/sum[r];
#pragma unroll
        for (int j = 0; j < 8; j++) {
            const float2 o = __half22float2(*(const half2 *) &O[j][r]);
            *(half2 *) (smem + ax_off16(row, j) + (lane % 4)*4) = __float22half2_rn(make_float2(o.x*d, o.y*d));
        }
    }
    __syncthreads();
#pragma unroll
    for (int i = t; i < TQ*8; i += WQ*32) {
        const int row = i >> 3, u = i & 7;
        if (q0 + row >= S) {
            continue;
        }
        const int64_t tok = first + q0 + row;
        const float   g   = gate[tok*H + h], n = gain[h];
        half2         o[4], v[4];
        *(uint4 *) o = *(const uint4 *) (smem + ax_off16(row, u));
        *(uint4 *) v = *((const uint4 *) (V + (int64_t) (q0 + row)*3*inner) + u);
#pragma unroll
        for (int c = 0; c < 4; c++) {
            const float2 a = __half22float2(o[c]), b = __half22float2(v[c]);
            o[c] = __float22half2_rn(make_float2((a.x + n*b.x)*g, (a.y + n*b.y)*g));
        }
        *((uint4 *) (out + tok*inner + h*AX_HEAD) + u) = *(const uint4 *) o;
    }
}
