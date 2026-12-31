#include "gdn-mix.cuh"

static constexpr int GM_HEAD = 128, GM_LANES = 32, GM_EACH = GM_HEAD/GM_LANES;

bool ggml_cuda_gdn_mix_supported(int device, const ggml_tensor * dst) {
    return GGML_CUDA_CC_IS_NVIDIA(ggml_cuda_info().devices[device].cc) && ggml_get_op_params_i32(dst, 0) == GM_HEAD;
}

// one warp per head and row, the four floats a lane holds sit next to each other
static __global__ void gm_kernel(const float * x, const float * taps, float * out, const int C, const int S, const int reach, const int unit, const int raw, const int wide) {
    const int id = blockIdx.x*blockDim.y + threadIdx.y, lane = threadIdx.x, heads = C/GM_HEAD;
    const int row = blockIdx.y, head = id;
    if (head >= heads) {
        return;
    }
    const int    at = head*GM_HEAD + lane*GM_EACH;
    float        v[GM_EACH] = {};
    for (int tap = 0; tap < reach; tap++) {
        const int from = row + tap - (reach - 1);
        if (from < 0) {
            continue;
        }
        const float4 a = *(const float4 *) (x + (int64_t) from*C + at), w = *(const float4 *) (taps + tap*C + at);
        v[0] += a.x*w.x;
        v[1] += a.y*w.y;
        v[2] += a.z*w.z;
        v[3] += a.w*w.w;
    }
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < GM_EACH; i++) {
        v[i] = v[i]/(1.0f + expf(-v[i]));
        sum += v[i]*v[i];
    }
    float * to = out + (int64_t) row*wide;
    if (head < raw) {
        *(float4 *) (to + C + at) = make_float4(v[0], v[1], v[2], v[3]);
    }
    float scale = 1.0f;
    if (head < unit) {
#pragma unroll
        for (int hop = GM_LANES/2; hop > 0; hop /= 2) {
            sum += __shfl_xor_sync(0xffffffff, sum, hop);
        }
        scale = rsqrtf(sum + 1e-6f);
    }
    *(float4 *) (to + at) = make_float4(v[0]*scale, v[1]*scale, v[2]*scale, v[3]*scale);
}

void ggml_cuda_op_gdn_mix(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * x = dst->src[0], * taps = dst->src[1];
    const int           C = (int) x->ne[0], S = (int) x->ne[1], heads = C/GM_HEAD, unit = ggml_get_op_params_i32(dst, 1), raw = ggml_get_op_params_i32(dst, 2);
    gm_kernel<<<dim3((heads + 7)/8, S), dim3(GM_LANES, 8), 0, ctx.stream()>>>((const float *) x->data, (const float *) taps->data, (float *) dst->data, C, S, (int) taps->ne[1], unit, raw, (int) dst->ne[0]);
    CUDA_CHECK(cudaGetLastError());
}
