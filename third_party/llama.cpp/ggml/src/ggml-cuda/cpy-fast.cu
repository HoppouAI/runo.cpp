#include "cpy-fast.cuh"

#include <type_traits>

static constexpr int CF_TILE = 32;

struct cf_layout {
    int     ne[4];
    int64_t sb[4];
    int64_t db[4];
};

struct __align__(8) cf_half4 {
    half x, y, z, w;
};

template <typename T> struct cf_vec4;
template <> struct cf_vec4<float> { using type = float4;   };
template <> struct cf_vec4<half>  { using type = cf_half4; };

// both sides have whole rows, four values per thread
template <typename S, typename D>
static __global__ void cpy_rows_kernel(const char * __restrict__ src, char * __restrict__ dst, const cf_layout l, const uint32_t total,
        const uint3 d0, const uint3 d1, const uint3 d2) {
    const uint32_t idx = blockIdx.x*blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    const uint32_t row = fastdiv(idx, d0), i0 = idx - row*(l.ne[0]/4);
    const uint32_t r2  = fastdiv(row, d1), i1 = row - r2*l.ne[1];
    const uint32_t i3  = fastdiv(r2, d2),  i2 = r2 - i3*l.ne[2];
    using S4 = typename cf_vec4<S>::type;
    using D4 = typename cf_vec4<D>::type;
    const S4 v = ((const S4 *) (src + i1*l.sb[1] + i2*l.sb[2] + i3*l.sb[3]))[i0];
    D4 &     o = ((D4 *) (dst + i1*l.db[1] + i2*l.db[2] + i3*l.db[3]))[i0];
    if constexpr (std::is_same_v<S, D>) {
        o = v;
    } else {
        D4 r;
        r.x = static_cast<D>(v.x);
        r.y = static_cast<D>(v.y);
        r.z = static_cast<D>(v.z);
        r.w = static_cast<D>(v.w);
        o   = r;
    }
}

// dim 0 of dst runs across the rows of src and dim k along them, tiles turn in shared memory so both sides stay in order
template <typename S, typename D>
static __global__ void cpy_tiles_kernel(const char * __restrict__ src, char * __restrict__ dst, const cf_layout l, const int k, const int a, const int b) {
    // the odd pitch keeps a column off a single memory bank
    __shared__ D tile[CF_TILE][CF_TILE + (sizeof(D) == 4 ? 1 : 2)];
    const int x0 = blockIdx.x*CF_TILE, y0 = blockIdx.y*CF_TILE, ia = blockIdx.z % l.ne[a], ib = blockIdx.z / l.ne[a];
    const char * s = src + ia*l.sb[a] + ib*l.sb[b];
    char *       d = dst + ia*l.db[a] + ib*l.db[b];
    const int    lane = threadIdx.x % CF_TILE, first = threadIdx.x / CF_TILE, step = blockDim.x / CF_TILE;
    if (y0 + lane < l.ne[k]) {
        for (int j = first; j < CF_TILE && x0 + j < l.ne[0]; j += step) {
            tile[j][lane] = static_cast<D>(*(const S *) (s + (x0 + j)*l.sb[0] + (y0 + lane)*l.sb[k]));
        }
    }
    __syncthreads();
    if (x0 + lane < l.ne[0]) {
        for (int j = first; j < CF_TILE && y0 + j < l.ne[k]; j += step) {
            *(D *) (d + (x0 + lane)*l.db[0] + (y0 + j)*l.db[k]) = tile[lane][j];
        }
    }
}

template <typename S, typename D>
static bool cpy_fast_typed(ggml_backend_cuda_context & ctx, const ggml_tensor * src, ggml_tensor * dst) {
    const int64_t ne = ggml_nelements(src);
    cf_layout     l;
    for (int i = 0; i < 4; i++) {
        l.ne[i] = (int) src->ne[i];
        l.sb[i] = (int64_t) src->nb[i];
        l.db[i] = (int64_t) dst->nb[i];
    }
    if (ne == 0 || ne >= INT_MAX || l.db[0] != (int64_t) sizeof(D)) {
        return false;
    }
    const char * s = (const char *) src->data;
    char *       d = (char *) dst->data;
    // reading while writing the same memory only works when nothing moves
    if (s < d + ggml_nbytes(dst) && d < s + ggml_nbytes(src)) {
        return false;
    }
    cudaStream_t stream = ctx.stream();
    if (l.sb[0] == (int64_t) sizeof(S)) {
        auto aligned = [&](const char * p, const int64_t * b, size_t t) {
            return ((uintptr_t) p | b[1] | b[2] | b[3]) % (4*t) == 0;
        };
        if (l.ne[0] % 4 != 0 || !aligned(s, l.sb, sizeof(S)) || !aligned(d, l.db, sizeof(D))) {
            return false;
        }
        const uint32_t total = (uint32_t) (ne/4);
        cpy_rows_kernel<S, D><<<(total + 255)/256, 256, 0, stream>>>(s, d, l, total, init_fastdiv_values(l.ne[0]/4), init_fastdiv_values(l.ne[1]), init_fastdiv_values(l.ne[2]));
        CUDA_CHECK(cudaGetLastError());
        return true;
    }
    for (int k = 1; k < 4; k++) {
        if (l.sb[k] != (int64_t) sizeof(S) || l.ne[k] < 8) {
            continue;
        }
        const int a = k == 1 ? 2 : 1, b = k == 3 ? 2 : 3;
        if ((int64_t) l.ne[a]*l.ne[b] > 65535 || (l.ne[k] + CF_TILE - 1)/CF_TILE > 65535) {
            return false;
        }
        const dim3 grid((l.ne[0] + CF_TILE - 1)/CF_TILE, (l.ne[k] + CF_TILE - 1)/CF_TILE, l.ne[a]*l.ne[b]);
        cpy_tiles_kernel<S, D><<<grid, 256, 0, stream>>>(s, d, l, k, a, b);
        CUDA_CHECK(cudaGetLastError());
        return true;
    }
    return false;
}

bool ggml_cuda_cpy_fast(ggml_backend_cuda_context & ctx, const ggml_tensor * src, ggml_tensor * dst) {
    if (!ggml_are_same_shape(src, dst)) {
        return false;
    }
    const bool s32 = src->type == GGML_TYPE_F32, d32 = dst->type == GGML_TYPE_F32;
    if ((!s32 && src->type != GGML_TYPE_F16) || (!d32 && dst->type != GGML_TYPE_F16)) {
        return false;
    }
    if (s32) {
        return d32 ? cpy_fast_typed<float, float>(ctx, src, dst) : cpy_fast_typed<float, half>(ctx, src, dst);
    }
    return d32 ? cpy_fast_typed<half, float>(ctx, src, dst) : cpy_fast_typed<half, half>(ctx, src, dst);
}
