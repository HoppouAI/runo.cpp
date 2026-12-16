// flash attention forward for volta (sm_70) on mma.sync m8n8k4, used for big unmasked calls
#include "common.cuh"
#include "fattn-volta.cuh"

namespace {

#define VA_NEG_INF (-__builtin_huge_valf())
constexpr int BN = 64;

__device__ __forceinline__ void mma_rc(float (&c)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
#if __CUDA_ARCH__ >= 700
    asm("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ void mma_rr(float (&c)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
#if __CUDA_ARCH__ >= 700
    asm("mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ float ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ uint4 lds128(const half * p) { return *reinterpret_cast<const uint4 *>(p); }

// 16 byte chunks xor swizzled per row, every quarter warp fragment load lands on distinct banks
__device__ __forceinline__ int sw(int r) { return (r & 7) ^ ((r & 8) >> 1); }

template <int D, int ROWS, int THREADS>
struct Tile {
    static constexpr int CH = D / 8;
    static constexpr int N  = ROWS * CH / THREADS;
    static_assert((ROWS * CH) % THREADS == 0, "tile does not split evenly");
};

template <int D, int ROWS, int THREADS>
__device__ __forceinline__ void ldg_tile(uint4 (&r)[Tile<D, ROWS, THREADS>::N], const half * g, long long st, int row0, int nrows, int tid) {
    constexpr int CH = D / 8;
#pragma unroll
    for (int i = 0; i < Tile<D, ROWS, THREADS>::N; i++) {
        const int c = tid + i * THREADS, row = c / CH, ch = c % CH;
        if (row0 + row < nrows) {
            r[i] = __ldg(reinterpret_cast<const uint4 *>(g + (long long) (row0 + row) * st + ch * 8));
        } else {
            r[i] = make_uint4(0, 0, 0, 0);
        }
    }
}

template <int D, int ROWS, int THREADS>
__device__ __forceinline__ void sts_tile(half * s, const uint4 (&r)[Tile<D, ROWS, THREADS>::N], int tid) {
    constexpr int CH = D / 8;
#pragma unroll
    for (int i = 0; i < Tile<D, ROWS, THREADS>::N; i++) {
        const int c = tid + i * THREADS, row = c / CH, ch = c % CH;
        *reinterpret_cast<uint4 *>(s + row * D + ((ch ^ sw(row)) << 3)) = r[i];
    }
}

template <int D, int WARPS>
constexpr int pair_smem_bytes() {
    constexpr int kv = 2 * BN * D * 2, q = 16 * WARPS * D * 2, pa = WARPS * 16 * BN * 2 + WARPS * 16 * 4;
    return kv + (q > pa ? q : pa);
}

// warp pairs share pv: each warp does half of d for both warps' rows, so every v fragment feeds two mmas
template <int D, int WARPS, int MINB>
__global__ void __launch_bounds__(WARPS * 32, MINB) fa_volta_kernel(
    const half * __restrict__ Q, const half * __restrict__ K, const half * __restrict__ V, float * __restrict__ O,
    int Nq, int Nk, int group,
    long long sqb, long long sqh, long long sqt,
    long long skb, long long skh, long long skt,
    long long svb, long long svh, long long svt,
    long long sob, long long soh, long long sot,
    float sl2) {
#if __CUDA_ARCH__ >= 700
    constexpr int THREADS = WARPS * 32, BM = 16 * WARPS, NJH = D / 32;
    static_assert(WARPS % 2 == 0, "pairs need an even warp count");
    extern __shared__ __align__(16) half smem[];
    half *  Ks = smem;
    half *  Vs = Ks + BN * D;
    half *  Qs = Vs + BN * D;
    half *  Pb = Qs;
    float * Al = reinterpret_cast<float *>(Pb + WARPS * 16 * BN);
    const int tid = threadIdx.x, warp = tid >> 5, l = tid & 31, pair = warp >> 1, hd = warp & 1;
    const int hi = l >> 4, t = (l & 3) + 4 * hi, rb = (l >> 2) & 1, cb = (l >> 3) & 1;
    half *  Pp = Pb + pair * 32 * BN;
    float * Ap = Al + pair * 32;
    const int b = blockIdx.z, h = blockIdx.y, m0 = blockIdx.x * BM, hk = h / group;
    const half * Qg = Q + b * sqb + h * sqh;
    const half * Kg = K + b * skb + hk * skh;
    const half * Vg = V + b * svb + hk * svh;
    const int ntiles = (Nk + BN - 1) / BN;

    uint4 kpre[Tile<D, BN, THREADS>::N], vpre[Tile<D, BN, THREADS>::N];
    {
        uint4 r[Tile<D, BM, THREADS>::N];
        ldg_tile<D, BM, THREADS>(r, Qg, sqt, m0, Nq, tid);
        ldg_tile<D, BN, THREADS>(kpre, Kg, skt, 0, Nk, tid);
        ldg_tile<D, BN, THREADS>(vpre, Vg, svt, 0, Nk, tid);
        sts_tile<D, BM, THREADS>(Qs, r, tid);
        sts_tile<D, BN, THREADS>(Ks, kpre, tid);
    }
    __syncthreads();
    const int    qrow = 16 * warp + 8 * rb + t, qsw = sw(qrow);
    const half * qp   = Qs + qrow * D;
    uint4        qf[D / 8];
#pragma unroll
    for (int kc = 0; kc < D / 8; kc++) {
        qf[kc] = lds128(qp + ((kc ^ qsw) << 3));
    }
    __syncthreads();

    float o[2][NJH][8];
#pragma unroll
    for (int rg = 0; rg < 2; rg++)
#pragma unroll
        for (int jd = 0; jd < NJH; jd++)
#pragma unroll
            for (int i = 0; i < 8; i++) o[rg][jd][i] = 0.f;
    float        mrow0 = VA_NEG_INF, mrow1 = VA_NEG_INF, lrow0 = 0.f, lrow1 = 0.f;
    const half * kp         = Ks + (8 * cb + t) * D;
    const int    ksw        = sw(8 * cb + t);
    const int    prow       = 8 * rb + t;
    const int    psw        = sw(prow);
    const int    wrow       = 8 * rb + (l & 1) + 4 * hi;
    const bool   row_writer = (l & 2) == 0 && cb == 0;
    const int    vc0        = (hd * (D / 8) + NJH * (2 * cb + hi)) >> 1;

    for (int j = 0; j < ntiles; j++) {
        const int n0 = j * BN;
        sts_tile<D, BN, THREADS>(Vs, vpre, tid);
        if (j + 1 < ntiles) ldg_tile<D, BN, THREADS>(vpre, Vg, svt, n0 + BN, Nk, tid);

        float s[BN / 16][8];
#pragma unroll
        for (int jj = 0; jj < BN / 16; jj++)
#pragma unroll
            for (int i = 0; i < 8; i++) s[jj][i] = 0.f;
        {
            uint4 kb[2][BN / 16];
#pragma unroll
            for (int jj = 0; jj < BN / 16; jj++) kb[0][jj] = lds128(kp + jj * 16 * D + (ksw << 3));
#pragma unroll
            for (int kc = 0; kc < D / 8; kc++) {
                const int cur = kc & 1;
                if (kc + 1 < D / 8) {
#pragma unroll
                    for (int jj = 0; jj < BN / 16; jj++) kb[cur ^ 1][jj] = lds128(kp + jj * 16 * D + (((kc + 1) ^ ksw) << 3));
                }
                const uint4 a = qf[kc];
#pragma unroll
                for (int jj = 0; jj < BN / 16; jj++) mma_rc(s[jj], a.x, a.y, kb[cur][jj].x, kb[cur][jj].y);
#pragma unroll
                for (int jj = 0; jj < BN / 16; jj++) mma_rc(s[jj], a.z, a.w, kb[cur][jj].z, kb[cur][jj].w);
            }
        }

        if (j + 1 < ntiles) ldg_tile<D, BN, THREADS>(kpre, Kg, skt, n0 + BN, Nk, tid);

        if (n0 + BN > Nk) {
#pragma unroll
            for (int jj = 0; jj < BN / 16; jj++)
#pragma unroll
                for (int i = 0; i < 8; i++)
                    if (n0 + 16 * jj + 8 * cb + (i & 1) + (l & 2) + (i & 4) >= Nk) s[jj][i] = VA_NEG_INF;
        }
        float mx0 = VA_NEG_INF, mx1 = VA_NEG_INF;
#pragma unroll
        for (int jj = 0; jj < BN / 16; jj++) {
            mx0 = fmaxf(mx0, fmaxf(fmaxf(s[jj][0], s[jj][1]), fmaxf(s[jj][4], s[jj][5])));
            mx1 = fmaxf(mx1, fmaxf(fmaxf(s[jj][2], s[jj][3]), fmaxf(s[jj][6], s[jj][7])));
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 8));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 8));
        const float mn0 = fmaxf(mrow0, mx0 * sl2), mn1 = fmaxf(mrow1, mx1 * sl2);
        const float base0 = mn0 == VA_NEG_INF ? 0.f : mn0, base1 = mn1 == VA_NEG_INF ? 0.f : mn1;
        const float al0 = ex2(mrow0 - base0), al1 = ex2(mrow1 - base1);
        lrow0 *= al0;
        lrow1 *= al1;
        mrow0 = mn0;
        mrow1 = mn1;
        if (row_writer) {
            Ap[16 * hd + wrow]     = al0;
            Ap[16 * hd + wrow + 2] = al1;
        }

#pragma unroll
        for (int jj = 0; jj < BN / 16; jj++) {
            float p[8];
#pragma unroll
            for (int i = 0; i < 8; i++) p[i] = ex2(fmaf(s[jj][i], sl2, (i & 2) ? -base1 : -base0));
            lrow0 += (p[0] + p[1]) + (p[4] + p[5]);
            lrow1 += (p[2] + p[3]) + (p[6] + p[7]);
            const int ch = 2 * jj + cb, off = l & 2;
            const int ra = 16 * hd + wrow, rc = ra + 2;
            half *    pa = Pp + ra * BN + ((ch ^ sw(ra)) << 3) + off;
            half *    pc = Pp + rc * BN + ((ch ^ sw(rc)) << 3) + off;
            *reinterpret_cast<half2 *>(pa)     = __floats2half2_rn(p[0], p[1]);
            *reinterpret_cast<half2 *>(pa + 4) = __floats2half2_rn(p[4], p[5]);
            *reinterpret_cast<half2 *>(pc)     = __floats2half2_rn(p[2], p[3]);
            *reinterpret_cast<half2 *>(pc + 4) = __floats2half2_rn(p[6], p[7]);
        }
        __syncthreads();

        {
            float a[2][2];
#pragma unroll
            for (int rg = 0; rg < 2; rg++) {
                a[rg][0] = Ap[16 * rg + wrow];
                a[rg][1] = Ap[16 * rg + wrow + 2];
            }
            if (!__all_sync(0xffffffffu, a[0][0] == 1.f && a[0][1] == 1.f && a[1][0] == 1.f && a[1][1] == 1.f)) {
#pragma unroll
                for (int rg = 0; rg < 2; rg++)
#pragma unroll
                    for (int jd = 0; jd < NJH; jd++) {
                        o[rg][jd][0] *= a[rg][0]; o[rg][jd][1] *= a[rg][0]; o[rg][jd][4] *= a[rg][0]; o[rg][jd][5] *= a[rg][0];
                        o[rg][jd][2] *= a[rg][1]; o[rg][jd][3] *= a[rg][1]; o[rg][jd][6] *= a[rg][1]; o[rg][jd][7] *= a[rg][1];
                    }
            }
        }
        {
            uint4 pa[2][2], vb[2][NJH / 2];
#pragma unroll
            for (int rg = 0; rg < 2; rg++) pa[0][rg] = lds128(Pp + (16 * rg + prow) * BN + (psw << 3));
            {
                const int vr = l & 3;
#pragma unroll
                for (int c = 0; c < NJH / 2; c++) vb[0][c] = lds128(Vs + vr * D + (((vc0 + c) ^ sw(vr)) << 3));
            }
#pragma unroll
            for (int ks = 0; ks < BN / 4; ks++) {
                const int cur = ks & 1, pc = (ks >> 1) & 1;
                if (ks + 1 < BN / 4) {
                    const int vr = 4 * (ks + 1) + (l & 3);
#pragma unroll
                    for (int c = 0; c < NJH / 2; c++) vb[cur ^ 1][c] = lds128(Vs + vr * D + (((vc0 + c) ^ sw(vr)) << 3));
                    if (ks & 1) {
#pragma unroll
                        for (int rg = 0; rg < 2; rg++) pa[pc ^ 1][rg] = lds128(Pp + (16 * rg + prow) * BN + ((((ks + 1) >> 1) ^ psw) << 3));
                    }
                }
#pragma unroll
                for (int rg = 0; rg < 2; rg++) {
                    const uint32_t a0 = (ks & 1) ? pa[pc][rg].z : pa[pc][rg].x, a1 = (ks & 1) ? pa[pc][rg].w : pa[pc][rg].y;
#pragma unroll
                    for (int c = 0; c < NJH / 2; c++) {
                        mma_rr(o[rg][2 * c], a0, a1, vb[cur][c].x, vb[cur][c].y);
                        mma_rr(o[rg][2 * c + 1], a0, a1, vb[cur][c].z, vb[cur][c].w);
                    }
                }
            }
        }
        if (j + 1 < ntiles) sts_tile<D, BN, THREADS>(Ks, kpre, tid);
        __syncthreads();
    }

    lrow0 += __shfl_xor_sync(0xffffffffu, lrow0, 2);
    lrow1 += __shfl_xor_sync(0xffffffffu, lrow1, 2);
    lrow0 += __shfl_xor_sync(0xffffffffu, lrow0, 8);
    lrow1 += __shfl_xor_sync(0xffffffffu, lrow1, 8);
    if (row_writer) {
        Ap[16 * hd + wrow]     = lrow0 > 0.f ? 1.f / lrow0 : 0.f;
        Ap[16 * hd + wrow + 2] = lrow1 > 0.f ? 1.f / lrow1 : 0.f;
    }
    __syncthreads();
    float *   Og = O + b * sob + h * soh;
    const int ua = hd * (D / 8) + NJH * (2 * cb), ub = hd * (D / 8) + NJH * (2 * cb + 1);
#pragma unroll
    for (int rg = 0; rg < 2; rg++) {
        const float inv0 = Ap[16 * rg + wrow], inv1 = Ap[16 * rg + wrow + 2];
        const int   r0 = m0 + 32 * pair + 16 * rg + wrow, r1 = r0 + 2;
#pragma unroll
        for (int jd = 0; jd < NJH; jd++) {
            const int da = 4 * (ua + jd) + (l & 2), db = 4 * (ub + jd) + (l & 2);
            if (r0 < Nq) {
                *reinterpret_cast<float2 *>(Og + r0 * sot + da) = make_float2(o[rg][jd][0] * inv0, o[rg][jd][1] * inv0);
                *reinterpret_cast<float2 *>(Og + r0 * sot + db) = make_float2(o[rg][jd][4] * inv0, o[rg][jd][5] * inv0);
            }
            if (r1 < Nq) {
                *reinterpret_cast<float2 *>(Og + r1 * sot + da) = make_float2(o[rg][jd][2] * inv1, o[rg][jd][3] * inv1);
                *reinterpret_cast<float2 *>(Og + r1 * sot + db) = make_float2(o[rg][jd][6] * inv1, o[rg][jd][7] * inv1);
            }
        }
    }
#endif
}

// q comes in as f32 with any strides, out goes [b][t][h][d] f16
__global__ void q_to_f16(const char * __restrict__ src, half * __restrict__ dst, int D, int H, int T,
                         size_t nb1, size_t nb2, size_t nb3) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t n = (int64_t) D * H * T * gridDim.y;
    if (i >= (int64_t) D * H * T) return;
    const int d = i % D, h = (i / D) % H, t = (int) (i / ((int64_t) D * H));
    const int b = blockIdx.y;
    const float v = *reinterpret_cast<const float *>(src + (size_t) d * 4 + t * nb1 + h * nb2 + b * nb3);
    dst[(int64_t) b * D * H * T + i] = __float2half(v);
    (void) n;
}

template <int D, int WARPS, int MINB>
void launch(const half * q, const half * k, const half * v, float * o, int B, int Hq, int Hkv, int Nq, int Nk, const long long * st,
            float scale, cudaStream_t stream) {
    constexpr int BM   = 16 * WARPS;
    constexpr int smem = pair_smem_bytes<D, WARPS>();
    static bool   ready[GGML_CUDA_MAX_DEVICES] = {};
    const int     dev                          = ggml_cuda_get_device();
    if (!ready[dev]) {
        CUDA_CHECK(cudaFuncSetAttribute(fa_volta_kernel<D, WARPS, MINB>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
        ready[dev] = true;
    }
    dim3 grid((Nq + BM - 1) / BM, Hq, B);
    fa_volta_kernel<D, WARPS, MINB><<<grid, WARPS * 32, smem, stream>>>(q, k, v, o, Nq, Nk, Hq / Hkv, st[0], st[1], st[2], st[3], st[4], st[5],
                                                                       st[6], st[7], st[8], st[9], st[10], st[11], scale * 1.4426950408889634f);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace

bool ggml_cuda_flash_attn_ext_volta_supported(int device, const ggml_tensor * dst) {
    static const bool disabled = getenv("GGML_CUDA_NO_VOLTA_FA") != nullptr;
    if (disabled) return false;
    if (ggml_cuda_info().devices[device].cc != GGML_CUDA_CC_VOLTA) return false;
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    for (int i = 3; i < GGML_MAX_SRC; i++) {
        if (dst->src[i] != nullptr) return false;
    }
    if (ggml_get_op_params_i32(dst, 4) != 0) return false;
    if (Q->type != GGML_TYPE_F32 || K->type != GGML_TYPE_F16 || V->type != GGML_TYPE_F16 || dst->type != GGML_TYPE_F32) return false;
    const int64_t D = Q->ne[0];
    if ((D != 128 && D != 64) || K->ne[0] != D || V->ne[0] != D) return false;
    if (Q->ne[1] < 64 || Q->ne[2] % K->ne[2] != 0 || K->ne[2] != V->ne[2] || Q->ne[3] != K->ne[3]) return false;
    float max_bias, softcap;
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&softcap, (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f || softcap != 0.0f) return false;
    if (K->nb[0] != 2 || V->nb[0] != 2 || ((uintptr_t) K->data & 15) || ((uintptr_t) V->data & 15)) return false;
    for (int i = 1; i < 4; i++) {
        if (K->nb[i] % 16 != 0 || V->nb[i] % 16 != 0) return false;
    }
    return ggml_is_contiguous(dst);
}

void ggml_cuda_flash_attn_ext_volta(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    const int D = (int) Q->ne[0], Nq = (int) Q->ne[1], Hq = (int) Q->ne[2], B = (int) Q->ne[3];
    const int Nk = (int) K->ne[1], Hkv = (int) K->ne[2];
    float     scale;
    memcpy(&scale, (const float *) dst->op_params + 0, sizeof(float));
    cudaStream_t stream = ctx.stream();

    ggml_cuda_pool_alloc<half> q16(ctx.pool(), (size_t) D * Nq * Hq * B);
    const int64_t per_b = (int64_t) D * Hq * Nq;
    dim3          qgrid((unsigned) ((per_b + 255) / 256), (unsigned) B);
    q_to_f16<<<qgrid, 256, 0, stream>>>((const char *) Q->data, q16.get(), D, Hq, Nq, Q->nb[1], Q->nb[2], Q->nb[3]);

    // strides in elements, q and o are [b][t][h][d], k and v keep their own layout
    const long long st[12] = {
        (long long) per_b,           (long long) D,               (long long) D * Hq,
        (long long) (K->nb[3] / 2),  (long long) (K->nb[2] / 2),  (long long) (K->nb[1] / 2),
        (long long) (V->nb[3] / 2),  (long long) (V->nb[2] / 2),  (long long) (V->nb[1] / 2),
        (long long) per_b,           (long long) D,               (long long) D * Hq,
    };
    const half * k = (const half *) K->data;
    const half * v = (const half *) V->data;
    float *      o = (float *) dst->data;
    if (D == 128) {
        launch<128, 8, 1>(q16.get(), k, v, o, B, Hq, Hkv, Nq, Nk, st, scale, stream);
    } else {
        launch<64, 4, 3>(q16.get(), k, v, o, B, Hq, Hkv, Nq, Nk, st, scale, stream);
    }
}
