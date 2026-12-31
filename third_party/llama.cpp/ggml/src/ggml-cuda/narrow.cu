#include "narrow.cuh"
#include "conv2d-flat.cuh"
#include "ggml-impl.h"
#include "mul-mat-post.cuh"

#include <type_traits>

static bool nw_noop(const ggml_tensor * t) {
    return t->op == GGML_OP_NONE || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE;
}

int ggml_cuda_next_real(const ggml_cgraph * cgraph, int i) {
    for (i++; i < cgraph->n_nodes && nw_noop(cgraph->nodes[i]); i++) {}
    return i;
}

static bool nw_collect(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i, std::vector<const ggml_tensor *> & marks) {
    const ggml_tensor * t    = cgraph->nodes[i];
    int                 left = ggml_node_get_use_count(cgraph, i);
    if (left == 0 || (t->flags & GGML_TENSOR_FLAG_OUTPUT) || t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) {
        return false;
    }
    marks.push_back(t);
    for (int j = i + 1; j < cgraph->n_nodes && j < i + 48 && left > 0; j++) {
        const ggml_tensor * n = cgraph->nodes[j];
        for (int s = 0; s < GGML_MAX_SRC; s++) {
            if (n->src[s] != t) {
                continue;
            }
            const bool same = nw_noop(n) && n->data == t->data && ggml_nelements(n) == ggml_nelements(t);
            if (same ? !nw_collect(ctx, cgraph, j, marks) : !(s == 1 && ggml_cuda_mul_mat_is_cublas_f16(ctx, n))) {
                return false;
            }
            left--;
        }
    }
    return left == 0;
}

void ggml_cuda_narrow_begin(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph) {
    static const bool off = getenv("GGML_CUDA_NO_NARROW") != nullptr;
    ctx.narrow.clear();
    ctx.narrow_on = false;
    if (off || !fast_fp16_hardware_available(ggml_cuda_info().devices[ctx.device].cc)) {
        return;
    }
    for (int i = 0; i < cgraph->n_nodes && !ctx.narrow_on; i++) {
        const ggml_tensor * t = cgraph->nodes[i];
        ctx.narrow_on = t->op == GGML_OP_MUL_MAT && ggml_get_op_params_i32(t, 1) == GGML_HINT_F16_BULK;
    }
}

bool ggml_cuda_narrow_mark(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    std::vector<const ggml_tensor *> marks;
    if (!ctx.narrow_on || !nw_collect(ctx, cgraph, i, marks)) {
        return false;
    }
    ctx.narrow.insert(marks.begin(), marks.end());
    return true;
}

static bool nw_apart(const ggml_tensor * a, const ggml_tensor * b) {
    const char * a0 = (const char *) a->data, * b0 = (const char *) b->data;
    return a0 + ggml_nbytes(a) <= b0 || b0 + ggml_nbytes(b) <= a0;
}

static bool nw_plain(const ggml_tensor * t) {
    return t->type == GGML_TYPE_F32 && ggml_is_contiguous(t);
}

// a row vector as long as the rows of x
static const float * nw_row(const ggml_tensor * op, const ggml_tensor * x) {
    const ggml_tensor * v = op->src[0] == x ? op->src[1] : nullptr;
    return v && nw_plain(v) && ggml_nelements(v) == x->ne[0] && v->ne[0] == x->ne[0] ? (const float *) v->data : nullptr;
}

struct __align__(8) nw_half4 {
    half x, y, z, w;
};

// one warp per row, same formulas as norm.cu
template <bool rms, typename D>
static __global__ void nw_norm_kernel(const float * x, D * dst, const float * __restrict__ mul, const float * __restrict__ add,
        const int ncols, const int nrows, const float eps) {
    const int row = blockIdx.x*(blockDim.x/32) + threadIdx.x/32, lane = threadIdx.x % 32, n4 = ncols/4;
    if (row >= nrows) {
        return;
    }
    const float4 * xr = (const float4 *) (x + (int64_t) row*ncols);
    D *            dr = dst + (int64_t) row*ncols;
    float2 sum = make_float2(0.0f, 0.0f);
    for (int i = lane; i < n4; i += 32) {
        const float4 v = xr[i];
        sum.x += v.x + v.y + v.z + v.w;
        sum.y += v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w;
    }
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) {
        if constexpr (!rms) {
            sum.x += __shfl_xor_sync(0xFFFFFFFF, sum.x, s);
        }
        sum.y += __shfl_xor_sync(0xFFFFFFFF, sum.y, s);
    }
    const float mean  = rms ? 0.0f : sum.x/ncols;
    const float scale = rsqrtf(sum.y/ncols - mean*mean + eps);
    for (int i = lane; i < n4; i += 32) {
        const float4 v = xr[i], m = ((const float4 *) mul)[i];
        float4       r = make_float4((v.x - mean)*scale*m.x, (v.y - mean)*scale*m.y, (v.z - mean)*scale*m.z, (v.w - mean)*scale*m.w);
        if (add) {
            const float4 a = ((const float4 *) add)[i];
            r = make_float4(r.x + a.x, r.y + a.y, r.z + a.z, r.w + a.w);
        }
        if constexpr (std::is_same_v<D, half>) {
            nw_half4 h;
            h.x = __float2half(r.x);
            h.y = __float2half(r.y);
            h.z = __float2half(r.z);
            h.w = __float2half(r.w);
            ((nw_half4 *) dr)[i] = h;
        } else {
            ((float4 *) dr)[i] = r;
        }
    }
}

// attention output plus gain times v, times one gate per head
template <typename D>
static __global__ void nw_gate_kernel(const float * __restrict__ a, const char * __restrict__ v, const float * __restrict__ gain, const float * __restrict__ gate,
        D * __restrict__ dst, const int total, const int n0, const uint3 nd, const uint3 nh, const uint3 ns, const int64_t v1, const int64_t v2, const int64_t v3) {
    const int idx = blockIdx.x*blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    const uint32_t row = fastdiv((uint32_t) idx, nd), i0 = idx - row*(n0/2);
    float2         r   = ((const float2 *) a)[idx];
    if (v) {
        const uint32_t r2 = fastdiv(row, nh), h = row - r2*nh.z, i3 = fastdiv(r2, ns), i2 = r2 - i3*ns.z;
        const float2   f  = __half22float2(((const half2 *) (v + h*v1 + i2*v2 + i3*v3))[i0]);
        r.x += f.x*gain[h];
        r.y += f.y*gain[h];
    }
    const float g = gate[row];
    if constexpr (std::is_same_v<D, half>) {
        ((half2 *) dst)[idx] = __float22half2_rn(make_float2(r.x*g, r.y*g));
    } else {
        ((float2 *) dst)[idx] = make_float2(r.x*g, r.y*g);
    }
}

static int nw_fuse_norm(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i) {
    ggml_tensor *       n = cgraph->nodes[i];
    const ggml_tensor * x = n->src[0];
    if (i + 1 >= cgraph->n_nodes || !nw_plain(x) || !nw_plain(n) || x->ne[0] % 4 != 0 || ggml_nrows(x) >= INT_MAX/2 || ggml_node_get_use_count(cgraph, i) != 1) {
        return 0;
    }
    ggml_tensor * m   = cgraph->nodes[i + 1];
    const float * mul = m->op == GGML_OP_MUL ? nw_row(m, n) : nullptr, * add = nullptr;
    int           last = i + 1;
    if (!mul) {
        return 0;
    }
    if (n->op == GGML_OP_NORM && i + 2 < cgraph->n_nodes && cgraph->nodes[i + 2]->op == GGML_OP_ADD && ggml_node_get_use_count(cgraph, i + 1) == 1 && (add = nw_row(cgraph->nodes[i + 2], m))) {
        last = i + 2;
    }
    ggml_tensor * out = cgraph->nodes[last];
    const bool    apart = nw_apart(out, x);
    if ((!apart && out->data != x->data) || ((uintptr_t) mul | (uintptr_t) add | (uintptr_t) x->data | (uintptr_t) out->data) % 16 != 0) {
        return 0;
    }
    const bool narrow = apart && ggml_cuda_narrow_mark(ctx, cgraph, last);
    // the usual fusion takes the rest, it only skips the ones in place
    if (!narrow && (apart || (n->flags & GGML_TENSOR_FLAG_OUTPUT))) {
        return 0;
    }
    float eps;
    memcpy(&eps, n->op_params, sizeof(float));
    const int rows = (int) ggml_nrows(x), blocks = (rows + 7)/8;
    auto      run  = [&](auto kernel, auto * dst) {
        kernel<<<blocks, 256, 0, ctx.stream()>>>((const float *) x->data, dst, mul, add, (int) x->ne[0], rows, eps);
    };
    if (n->op == GGML_OP_NORM) {
        narrow ? run(nw_norm_kernel<false, half>, (half *) out->data) : run(nw_norm_kernel<false, float>, (float *) out->data);
    } else {
        narrow ? run(nw_norm_kernel<true, half>, (half *) out->data) : run(nw_norm_kernel<true, float>, (float *) out->data);
    }
    CUDA_CHECK(cudaGetLastError());
    return last - i;
}

// [cast v, mul gain, add to a,] mul gate
static int nw_fuse_gate(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i) {
    const ggml_tensor * a = nullptr, * v = nullptr, * gain = nullptr;
    int                 m = i;
    if (cgraph->nodes[i]->op == GGML_OP_CPY) {
        const ggml_tensor * cast = cgraph->nodes[i];
        const int           j = ggml_cuda_next_real(cgraph, i), k = ggml_cuda_next_real(cgraph, j);
        m = ggml_cuda_next_real(cgraph, k);
        if (m >= cgraph->n_nodes || cast->type != GGML_TYPE_F32 || cast->src[0]->type != GGML_TYPE_F16 || !ggml_is_contiguous(cast)) {
            return 0;
        }
        const ggml_tensor * mg = cgraph->nodes[j], * ad = cgraph->nodes[k];
        if (mg->op != GGML_OP_MUL || mg->src[0] != cast || ad->op != GGML_OP_ADD || ad->src[1] != mg || !ggml_are_same_shape(ad->src[0], mg) || !ggml_are_same_shape(cast->src[0], mg)) {
            return 0;
        }
        for (int c : { i, j, k }) {
            // a cast lists itself as its second source
            const int self = cgraph->nodes[c]->src[1] == cgraph->nodes[c];
            if (ggml_node_get_use_count(cgraph, c) != 1 + self || (cgraph->nodes[c]->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                return 0;
            }
        }
        a    = ad->src[0];
        v    = cast->src[0];
        gain = mg->src[1];
        if (cgraph->nodes[m]->src[0] != ad || gain->ne[0] != 1 || gain->ne[1] != mg->ne[1] || ggml_nelements(gain) != mg->ne[1] || !nw_plain(gain) ||
                v->nb[0] != 2 || (v->nb[1] | v->nb[2] | v->nb[3] | (uintptr_t) v->data) % 4 != 0) {
            return 0;
        }
    }
    ggml_tensor * mul = cgraph->nodes[m];
    if (mul->op != GGML_OP_MUL) {
        return 0;
    }
    const ggml_tensor * x = mul->src[0], * g = mul->src[1];
    a = a ? a : x;
    if (!nw_plain(x) || !nw_plain(g) || !nw_plain(a) || !nw_plain(mul) || g->ne[0] != 1 || g->ne[1] != x->ne[1] || g->ne[2] != x->ne[2] || g->ne[3] != x->ne[3] ||
            x->ne[0] % 2 != 0 || ggml_nelements(x) >= INT_MAX || !nw_apart(mul, g) || (v && !nw_apart(mul, v))) {
        return 0;
    }
    const bool narrow = nw_apart(mul, a) && ggml_cuda_narrow_mark(ctx, cgraph, m);
    if (!narrow && (!v || (mul->data != a->data && !nw_apart(mul, a)))) {
        return 0;
    }
    const int   total = (int) (ggml_nelements(x)/2);
    const uint3 nd = init_fastdiv_values(x->ne[0]/2), nh = init_fastdiv_values(x->ne[1]), ns = init_fastdiv_values(x->ne[2]);
    auto        run = [&](auto * dst) {
        nw_gate_kernel<<<(total + 255)/256, 256, 0, ctx.stream()>>>((const float *) a->data, v ? (const char *) v->data : nullptr,
            gain ? (const float *) gain->data : nullptr, (const float *) g->data, dst, total, (int) x->ne[0], nd, nh, ns,
            v ? (int64_t) v->nb[1] : 0, v ? (int64_t) v->nb[2] : 0, v ? (int64_t) v->nb[3] : 0);
    };
    if (narrow) {
        run((half *) mul->data);
    } else {
        run((float *) mul->data);
    }
    CUDA_CHECK(cudaGetLastError());
    return m - i;
}

int ggml_cuda_try_fuse_narrow(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i) {
    if (!ctx.narrow_on) {
        return 0;
    }
    switch (cgraph->nodes[i]->op) {
        case GGML_OP_NORM:
        case GGML_OP_RMS_NORM: return nw_fuse_norm(ctx, cgraph, i);
        case GGML_OP_CPY:
        case GGML_OP_MUL:      return nw_fuse_gate(ctx, cgraph, i);
        case GGML_OP_CONT:
        case GGML_OP_CONV_2D:  return ggml_cuda_try_fuse_conv2d_flat(ctx, cgraph, i);
        // nothing to fuse, it writes halves by itself once it is marked
        case GGML_OP_LANE_CONV: ggml_cuda_narrow_mark(ctx, cgraph, i); return 0;
        default:               return 0;
    }
}
