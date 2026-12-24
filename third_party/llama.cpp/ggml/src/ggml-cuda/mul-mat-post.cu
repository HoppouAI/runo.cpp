#include "mul-mat-post.cuh"
#include "convert.cuh"
#include "ggml-impl.h"

enum mm_post_act { MM_POST_NONE, MM_POST_GELU_ERF, MM_POST_TANH, MM_POST_SIGMOID };

// same formulas as unary.cu so fused and unfused graphs give the same bits
template <int act> static __device__ __forceinline__ float mm_post_apply(const float x) {
    if constexpr (act == MM_POST_GELU_ERF) {
        return 0.5f*x*(1.0f + erff(x*0.70710678118654752440084436210484f));
    } else if constexpr (act == MM_POST_TANH) {
        return tanhf(x);
    } else if constexpr (act == MM_POST_SIGMOID) {
        return 1.0f / (1.0f + expf(-x));
    } else {
        return x;
    }
}

template <int act, typename T, typename D>
static __global__ void mm_post_kernel(const T * t, const float * bias, const float * res, D * dst, const int total, const uint3 ncols, const uint3 nmat, const int bias_step) {
    const int idx = blockIdx.x*blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    float v = ggml_cuda_cast<float>(t[idx]);
    if (bias) {
        const int col = fastmodulo((uint32_t) idx, ncols);
        v += bias[bias_step ? col + bias_step*(int) fastdiv((uint32_t) idx, nmat) : col];
    }
    v = mm_post_apply<act>(v);
    if (res) {
        v = res[idx] + v;
    }
    dst[idx] = ggml_cuda_cast<D>(v);
}

template <typename T, typename D>
static void mm_post(ggml_backend_cuda_context & ctx, int act, const T * t, const ggml_tensor * bias, const ggml_tensor * res, D * dst, const ggml_tensor * mm) {
    const int     total = (int) ggml_nelements(mm);
    const uint3   ncols = init_fastdiv_values((uint64_t) mm->ne[0]);
    const float * b     = bias ? (const float *) bias->data : nullptr;
    const float * r     = res ? (const float *) res->data : nullptr;
    const uint3   nmat  = init_fastdiv_values((uint64_t) (mm->ne[0]*mm->ne[1]));
    const int     step  = bias && bias->ne[2] > 1 ? (int) bias->ne[0] : 0;
    const int     grid  = (total + 255)/256;
    cudaStream_t  s     = ctx.stream();
    switch (act) {
        case MM_POST_GELU_ERF: mm_post_kernel<MM_POST_GELU_ERF><<<grid, 256, 0, s>>>(t, b, r, dst, total, ncols, nmat, step); break;
        case MM_POST_TANH:     mm_post_kernel<MM_POST_TANH    ><<<grid, 256, 0, s>>>(t, b, r, dst, total, ncols, nmat, step); break;
        case MM_POST_SIGMOID:  mm_post_kernel<MM_POST_SIGMOID ><<<grid, 256, 0, s>>>(t, b, r, dst, total, ncols, nmat, step); break;
        default:               mm_post_kernel<MM_POST_NONE    ><<<grid, 256, 0, s>>>(t, b, r, dst, total, ncols, nmat, step); break;
    }
}

static int mm_post_act_of(const ggml_tensor * t) {
    switch (ggml_get_unary_op(t)) {
        case GGML_UNARY_OP_GELU_ERF: return MM_POST_GELU_ERF;
        case GGML_UNARY_OP_TANH:     return MM_POST_TANH;
        case GGML_UNARY_OP_SIGMOID:  return MM_POST_SIGMOID;
        default:                     return -1;
    }
}

static bool mm_post_plain(const ggml_tensor * t) {
    return t->type == GGML_TYPE_F32 && ggml_is_contiguous(t);
}

// one bias row for everything, or one per matrix of a batched mul_mat
static const ggml_tensor * mm_post_bias(const ggml_tensor * add, const ggml_tensor * x) {
    const ggml_tensor * b = add->src[0] == x ? add->src[1] : nullptr;
    if (!b || !mm_post_plain(b) || !mm_post_plain(add) || b->ne[0] != x->ne[0] || b->ne[1] != 1 || b->ne[3] != 1) {
        return nullptr;
    }
    return b->ne[2] == 1 || (b->ne[2] == x->ne[2] && x->ne[3] == 1) ? b : nullptr;
}

static const ggml_tensor * mm_post_res(const ggml_tensor * add, const ggml_tensor * x) {
    const ggml_tensor * r = add->src[0] == x ? add->src[1] : add->src[0];
    return r != x && mm_post_plain(r) && mm_post_plain(add) && ggml_are_same_shape(r, x) && ggml_are_same_shape(add, x) ? r : nullptr;
}

// element by element reads and writes are fine on the very same buffer, a shifted overlap is not
static bool mm_post_overlap_ok(const ggml_tensor * a, const ggml_tensor * b) {
    const char * a0 = (const char *) a->data;
    const char * b0 = (const char *) b->data;
    return a0 == b0 || a0 + ggml_nbytes(a) <= b0 || b0 + ggml_nbytes(b) <= a0;
}

struct mm_post_tail {
    const ggml_tensor * bias = nullptr;
    const ggml_tensor * res  = nullptr;
    int                 act  = MM_POST_NONE;
    int                 used = 0;
};

// what follows the mul_mat at node i: [add bias] then either [activation] or [add residual]
static mm_post_tail mm_post_match(const ggml_cgraph * cgraph, int i) {
    const ggml_tensor * mm = cgraph->nodes[i];
    mm_post_tail        t;
    const ggml_tensor * cur  = mm;
    auto                next = [&]() -> const ggml_tensor * {
        const int j = i + t.used + 1;
        return j < cgraph->n_nodes && ggml_node_get_use_count(cgraph, j - 1) == 1 && !(cur->flags & GGML_TENSOR_FLAG_OUTPUT) ? cgraph->nodes[j] : nullptr;
    };
    if (const ggml_tensor * n = next(); n && n->op == GGML_OP_ADD) {
        if ((t.bias = mm_post_bias(n, cur))) {
            t.used++;
            cur = n;
        }
    }
    const ggml_tensor * n = next();
    if (n && n->op == GGML_OP_UNARY && n->src[0] == cur && mm_post_plain(n) && mm_post_act_of(n) > 0) {
        t.act = mm_post_act_of(n);
        t.used++;
    } else if (n && n->op == GGML_OP_ADD && (n->src[0] == cur || n->src[1] == cur)) {
        if ((t.res = mm_post_res(n, cur))) {
            t.used++;
        }
    }
    const ggml_tensor * dst = cgraph->nodes[i + t.used];
    if (t.used && (!mm_post_overlap_ok(dst, mm) || (t.res && !mm_post_overlap_ok(dst, t.res)))) {
        return {};
    }
    return t;
}

int ggml_cuda_try_fuse_mul_mat_post(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    ggml_backend_cuda_context & ctx = *cuda_ctx;
    ggml_tensor *               mm  = cgraph->nodes[i];
    if (!ggml_cuda_mul_mat_is_cublas_f16(ctx, mm)) {
        return 0;
    }

    // mul_mat plus a cast of it to f16, the f16 is what cublas made in the first place
    if (i + 1 < cgraph->n_nodes) {
        ggml_tensor * cast = cgraph->nodes[i + 1];
        if (cast->op == GGML_OP_CPY && cast->src[0] == mm && cast->type == GGML_TYPE_F16 && ggml_is_contiguous(cast) &&
                ggml_are_same_shape(cast, mm)) {
            if (ggml_cuda_mul_mat_cublas_raw(ctx, mm->src[0], mm->src[1], mm, (half *) cast->data)) {
                if (ggml_node_get_use_count(cgraph, i) > 1 || (mm->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                    ggml_get_to_fp32_cuda(GGML_TYPE_F16)(cast->data, (float *) mm->data, ggml_nelements(mm), ctx.stream());
                }
            } else {
                ggml_get_to_fp16_cuda(GGML_TYPE_F32)(mm->data, (half *) cast->data, ggml_nelements(mm), ctx.stream());
            }
            return 1;
        }
    }

    const mm_post_tail a = mm_post_match(cgraph, i);
    if (!a.used) {
        return 0;
    }
    ggml_cuda_pool_alloc<half> h1(ctx.pool(), ggml_nelements(mm));
    const bool                 raw1 = ggml_cuda_mul_mat_cublas_raw(ctx, mm->src[0], mm->src[1], mm, h1.get());
    auto                       post = [&](const mm_post_tail & t, bool raw, const half * h, const ggml_tensor * m, auto * dst) {
        if (raw) {
            mm_post(ctx, t.act, h, t.bias, t.res, dst, m);
        } else {
            mm_post(ctx, t.act, (const float *) m->data, t.bias, t.res, dst, m);
        }
    };

    // when the activation only feeds another such mul_mat it can stay f16
    const int     last = i + a.used;
    ggml_tensor * out  = cgraph->nodes[last];
    if (a.act != MM_POST_NONE && last + 1 < cgraph->n_nodes && ggml_node_get_use_count(cgraph, last) == 1 && !(out->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        ggml_tensor * mm2 = cgraph->nodes[last + 1];
        if (mm2->op == GGML_OP_MUL_MAT && mm2->src[1] == out && ggml_cuda_mul_mat_is_cublas_f16(ctx, mm2)) {
            const mm_post_tail b = mm_post_match(cgraph, last + 1);
            if (b.used) {
                post(a, raw1, h1.get(), mm, h1.get());
                ggml_tensor in = *out;
                in.type        = GGML_TYPE_F16;
                in.data        = h1.get();
                for (int d = 0; d < GGML_MAX_DIMS; d++) {
                    in.nb[d] /= 2;
                }
                ggml_cuda_pool_alloc<half> h2(ctx.pool(), ggml_nelements(mm2));
                const bool                 raw2 = ggml_cuda_mul_mat_cublas_raw(ctx, mm2->src[0], &in, mm2, h2.get());
                post(b, raw2, h2.get(), mm2, (float *) cgraph->nodes[last + 1 + b.used]->data);
                return a.used + 1 + b.used;
            }
        }
    }
    post(a, raw1, h1.get(), mm, (float *) out->data);
    return a.used;
}
