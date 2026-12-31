// a depthwise conv over time, then some lanes further up and down added per channel, four channels a thread
#include "lane-conv.cuh"
#include "ggml-impl.h"

#include <type_traits>

// four halves in one load or store
typedef uint2 lane_half4;

struct lane_shape {
    uint3    nc, np, ns;
    int      reach, dilation, frames, lanes, taps;
    // a byte each, an array here would get copied to local memory by every thread
    uint64_t offsets[2];
    uint32_t total;
};

static __device__ __forceinline__ void lane_add(float4 & to, const float4 v, const float4 w) {
    to.x += v.x*w.x;
    to.y += v.y*w.y;
    to.z += v.z*w.z;
    to.w += v.w*w.w;
}

static __device__ __forceinline__ float4 lane_wide(const lane_half4 h) {
    const float2 a = __half22float2(*(const half2 *) &h.x), b = __half22float2(*(const half2 *) &h.y);
    return make_float4(a.x, a.y, b.x, b.y);
}

static __device__ __forceinline__ lane_half4 lane_small(const float4 v) {
    const half2 a = __float22half2_rn(make_float2(v.x, v.y)), b = __float22half2_rn(make_float2(v.z, v.w));
    return make_uint2(*(const uint32_t *) &a, *(const uint32_t *) &b);
}

static __global__ void lane_time_kernel(const float4 * __restrict__ x, const float4 * __restrict__ k, const float4 * __restrict__ b, lane_half4 * __restrict__ out, const lane_shape s) {
    // blocks that run side by side do the same channels at other frames, so the cache still has what they share
    const uint32_t part = blockIdx.x/s.frames, col = part*blockDim.x + threadIdx.x, wide = s.ns.z*s.nc.z;
    if (col >= wide) {
        return;
    }
    const int      t   = (int) (blockIdx.x - part*s.frames);
    const uint32_t idx = (uint32_t) t*wide + col, c = col - fastdiv(col, s.nc)*s.nc.z;
    const int64_t  hop = (int64_t) s.dilation*wide;
    float4         sum = b[c];
    for (int i = -s.reach; i <= s.reach; i++) {
        const int at = t + i*s.dilation;
        if (at >= 0 && at < s.frames) {
            lane_add(sum, x[(int64_t) idx + i*hop], k[(i + s.reach)*s.nc.z + c]);
        }
    }
    out[idx] = lane_small(sum);
}

template <typename D>
static __global__ void lane_mix_kernel(const lane_half4 * __restrict__ x, const float4 * __restrict__ k, D * __restrict__ out, const lane_shape s) {
    const uint32_t idx = blockIdx.x*blockDim.x + threadIdx.x;
    if (idx >= s.total) {
        return;
    }
    const uint32_t row = fastdiv(idx, s.nc), c = idx - row*s.nc.z;
    const int      p   = (int) (row - fastdiv(row, s.np)*s.np.z);
    float4         sum = lane_wide(x[idx]);
    for (int i = 0; i < s.taps; i++) {
        const int away = (int8_t) ((i < 8 ? s.offsets[0] : s.offsets[1]) >> (8*(i & 7))), at = p + away;
        if (at >= 0 && at < s.lanes) {
            lane_add(sum, lane_wide(x[(int64_t) idx + (int64_t) away*s.nc.z]), k[i*s.nc.z + c]);
        }
    }
    if constexpr (std::is_same_v<D, lane_half4>) {
        out[idx] = lane_small(sum);
    } else {
        out[idx] = sum;
    }
}

void ggml_cuda_op_lane_conv(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * x = dst->src[0], * k = dst->src[1], * taps = dst->src[2], * b = dst->src[3];
    const int64_t n4 = ggml_nelements(x)/4;
    GGML_ASSERT(x->ne[0] % 4 == 0 && n4 < INT_MAX && ggml_is_contiguous(x));

    lane_shape s;
    s.nc       = init_fastdiv_values(x->ne[0]/4);
    s.np       = init_fastdiv_values(x->ne[1]);
    s.ns       = init_fastdiv_values(x->ne[1]*x->ne[2]);
    s.reach    = (int) k->ne[1]/2;
    s.dilation = ggml_get_op_params_i32(dst, 0);
    s.frames   = (int) x->ne[3];
    s.lanes    = (int) x->ne[1];
    s.taps     = (int) taps->ne[1];
    s.total    = (uint32_t) n4;
    s.offsets[0] = s.offsets[1] = 0;
    for (int i = 0; i < s.taps; i++) {
        s.offsets[i/8] |= (uint64_t) (uint8_t) ggml_get_op_params_i32(dst, 1 + i) << (8*(i % 8));
    }

    ggml_cuda_pool_alloc<lane_half4> mid(ctx.pool(), n4);
    const int    blocks = (int) ((n4 + 255)/256);
    cudaStream_t stream = ctx.stream();
    lane_time_kernel<<<(int) (x->ne[0]/4*x->ne[1]*x->ne[2] + 255)/256*s.frames, 256, 0, stream>>>((const float4 *) x->data, (const float4 *) k->data, (const float4 *) b->data, mid.get(), s);
    // a matmul that reads halves next gets them right away
    if (ctx.narrow.count(dst)) {
        lane_mix_kernel<<<blocks, 256, 0, stream>>>((const lane_half4 *) mid.get(), (const float4 *) taps->data, (lane_half4 *) dst->data, s);
    } else {
        lane_mix_kernel<<<blocks, 256, 0, stream>>>((const lane_half4 *) mid.get(), (const float4 *) taps->data, (float4 *) dst->data, s);
    }
    CUDA_CHECK(cudaGetLastError());
}
