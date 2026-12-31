// flash attention for heads of 32 and smaller with a mask, one warp per query, only reads the keys its mask lets through
#include "fattn-band.cuh"
#include "axial-kernels.cuh"

static constexpr int BAND_WARPS   = 4;
static constexpr int BAND_QUERIES = 8;
static constexpr int BAND_MAX_KV  = 2048;

template <int D>
static __global__ void __launch_bounds__(BAND_WARPS * 32) flash_attn_band_kernel(
        const char * __restrict__ Q, const char * __restrict__ K, const char * __restrict__ V, const char * __restrict__ M,
        float * __restrict__ dst, const int n_q, const int n_kv, const int n_head,
        const int64_t q1, const int64_t q2, const int64_t q3, const int64_t k1, const int64_t k2, const int64_t k3,
        const int64_t v1, const int64_t v2, const int64_t v3, const int64_t m1, const int64_t m2, const int m_head, const float scale) {
    extern __shared__ __align__(16) char smem[];
    const int    warp = threadIdx.x / 32, lane = threadIdx.x % 32, ih = blockIdx.y, is = blockIdx.z;
    const char * kp   = K + is * k3 + ih * k2;
    const char * vp   = V + is * v3 + ih * v2;
    float *      w    = (float *) smem + warp * n_kv;

    // starting a block costs about as much as a short query, so each warp does a few
    const int per_block = BAND_WARPS * BAND_QUERIES, end = min(n_q, (int) (blockIdx.x + 1) * per_block);
    for (int iq = blockIdx.x * per_block + warp; iq < end; iq += BAND_WARPS) {
        const half *  mask = (const half *) (M + (ih % m_head) * m2 + iq * m1);
        const float * qp   = (const float *) (Q + is * q3 + ih * q2 + iq * q1);

        float q[D];
#pragma unroll
        for (int d = 0; d < D; d++) {
            q[d] = qp[d] * scale;
        }
        int   first = n_kv, last = 0;
        float top = -INFINITY;
        for (int j0 = 0; j0 < n_kv; j0 += 32) {
            const int      j    = j0 + lane;
            const float    bias = j < n_kv ? __half2float(mask[j]) : -INFINITY;
            const uint32_t seen = __ballot_sync(0xFFFFFFFF, bias != -INFINITY);
            if (seen == 0) {
                continue;
            }
            if (first == n_kv) {
                first = j0 + __ffs(seen) - 1;
            }
            last    = j0 + 32 - __clz(seen);
            float s = bias;
            if (bias != -INFINITY) {
                const uint4 * row = (const uint4 *) (kp + j * k1);
#pragma unroll
                for (int c = 0; c < D / 8; c++) {
                    const uint4   raw = __ldg(row + c);
                    const half2 * h   = (const half2 *) &raw;
#pragma unroll
                    for (int i = 0; i < 4; i++) {
                        const float2 f = __half22float2(h[i]);
                        s += q[8 * c + 2 * i] * f.x + q[8 * c + 2 * i + 1] * f.y;
                    }
                }
                top = fmaxf(top, s);
            }
            if (j < n_kv) {
                w[j] = s;
            }
        }
#pragma unroll
        for (int i = 16; i > 0; i >>= 1) {
            top = fmaxf(top, __shfl_xor_sync(0xFFFFFFFF, top, i));
        }
        __syncwarp();
        float sum = 0.0f;
        for (int j = first + lane; j < last; j += 32) {
            const float e = expf(w[j] - top);
            w[j]          = e;
            sum += e;
        }
#pragma unroll
        for (int i = 16; i > 0; i >>= 1) {
            sum += __shfl_xor_sync(0xFFFFFFFF, sum, i);
        }
        __syncwarp();
        if (lane < D) {
            float o = 0.0f;
            int   j = first;
            for (; j + 8 <= last; j += 8) {
                half h[8];
#pragma unroll
                for (int i = 0; i < 8; i++) {
                    h[i] = ((const half *) (vp + (j + i) * v1))[lane];
                }
#pragma unroll
                for (int i = 0; i < 8; i++) {
                    o += w[j + i] * __half2float(h[i]);
                }
            }
            for (; j < last; j++) {
                o += w[j] * __half2float(((const half *) (vp + j * v1))[lane]);
            }
            dst[(((int64_t) is * n_q + iq) * n_head + ih) * D + lane] = last > 0 ? o / sum : 0.0f;
        }
        __syncwarp();
    }
}

bool ggml_cuda_flash_attn_ext_band_supported(const ggml_tensor * dst) {
    const ggml_tensor * q = dst->src[0], * k = dst->src[1], * v = dst->src[2], * m = dst->src[3];
    if (!m || dst->src[4] || dst->src[5] || q->type != GGML_TYPE_F32 || k->type != GGML_TYPE_F16 || v->type != GGML_TYPE_F16 || m->type != GGML_TYPE_F16) {
        return false;
    }
    const int64_t D = q->ne[0];
    if ((D != 8 && D != 16 && D != 24 && D != 32) || v->ne[0] != D || k->ne[1] > BAND_MAX_KV || m->ne[0] < k->ne[1] || m->ne[1] < q->ne[1]) {
        return false;
    }
    if (q->ne[2] != k->ne[2] || q->ne[3] != k->ne[3] || m->ne[3] != 1 || q->ne[2] > 65535 || q->ne[3] > 65535) {
        return false;
    }
    if (q->nb[0] != 4 || k->nb[0] != 2 || v->nb[0] != 2 || k->nb[1] % 16 || k->nb[2] % 16 || k->nb[3] % 16 || k->view_offs % 16) {
        return false;
    }
    float params[3];
    memcpy(params, dst->op_params, sizeof(params));
    return params[1] == 0.0f && params[2] == 0.0f;
}

void ggml_cuda_flash_attn_ext_band(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * q = dst->src[0], * k = dst->src[1], * v = dst->src[2], * m = dst->src[3];
    float scale;
    memcpy(&scale, dst->op_params, sizeof(scale));
    const int  n_q = q->ne[1], n_kv = k->ne[1], H = q->ne[2], per_block = BAND_WARPS * BAND_QUERIES;
    const dim3 grid((n_q + per_block - 1) / per_block, H, q->ne[3]), block(BAND_WARPS * 32, 1, 1);
    const size_t smem   = (size_t) BAND_WARPS * n_kv * sizeof(float);
    cudaStream_t stream = ctx.stream();
    // graphs that asked for the half precision path get the tensor core version
    if (ctx.narrow_on && ggml_cuda_info().devices[ctx.device].cc >= GGML_CUDA_CC_AMPERE && q->ne[0] >= 16) {
        const dim3 groups((n_q + 31) / 32, H, q->ne[3]);
        const int  m_head = (int) m->ne[2];
        ggml_cuda_pool_alloc<int2> range(ctx.pool(), (size_t) groups.x * m_head);
        ax_window_range<<<dim3(groups.x, m_head), 32, 32 * sizeof(int2), stream>>>((const char *) m->data, range.get(), n_q, n_kv, m->nb[1], m->nb[2]);
        auto run_window = [&](auto kernel) {
            kernel<<<groups, 64, 16384, stream>>>((const char *) q->data, (const char *) k->data, (const char *) v->data, (const char *) m->data, range.get(),
                (float *) dst->data, n_q, n_kv, H, q->nb[1], q->nb[2], q->nb[3], k->nb[1], k->nb[2], k->nb[3], v->nb[1], v->nb[2], v->nb[3],
                m->nb[1], m->nb[2], m_head, scale);
        };
        switch (q->ne[0]) {
            case 16: run_window(ax_window_kernel<16>); break;
            case 24: run_window(ax_window_kernel<24>); break;
            default: run_window(ax_window_kernel<32>); break;
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    auto run = [&](auto kernel) {
        kernel<<<grid, block, smem, stream>>>((const char *) q->data, (const char *) k->data, (const char *) v->data, (const char *) m->data,
            (float *) dst->data, n_q, n_kv, H, q->nb[1], q->nb[2], q->nb[3], k->nb[1], k->nb[2], k->nb[3], v->nb[1], v->nb[2], v->nb[3],
            m->nb[1], m->nb[2], (int) m->ne[2], scale);
    };
    switch (q->ne[0]) {
        case 8:  run(flash_attn_band_kernel<8>);  break;
        case 16: run(flash_attn_band_kernel<16>); break;
        case 24: run(flash_attn_band_kernel<24>); break;
        case 32: run(flash_attn_band_kernel<32>); break;
        default: GGML_ABORT("fatal error");
    }
    CUDA_CHECK(cudaGetLastError());
}
