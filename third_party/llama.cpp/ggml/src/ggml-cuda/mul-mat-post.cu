#include "mul-mat-post.cuh"
#include "convert.cuh"
#include "narrow.cuh"
#include "unary.cuh"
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

// halves of a row to value times silu(gate) or sigmoid(gate)
template <bool sigmoid, typename T, typename D>
static __global__ void mm_glu_kernel(const T * t, const float * bias, D * dst, const int total, const uint3 half_cols, const int gate_at, const int val_at) {
    const int idx = blockIdx.x*blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    const int row = (int) fastdiv((uint32_t) idx, half_cols), col = idx - row*(int) half_cols.z;
    const T * r   = t + (int64_t) row*2*half_cols.z + col;
    float     g   = ggml_cuda_cast<float>(r[gate_at]), v = ggml_cuda_cast<float>(r[val_at]);
    if (bias) {
        g += bias[col + gate_at];
        v += bias[col + val_at];
    }
    dst[idx] = ggml_cuda_cast<D>(v * (sigmoid ? 1.0f / (1.0f + expf(-g)) : ggml_cuda_op_silu_single(g)));
}

struct mm_glu {
    int  last    = 0;
    bool sigmoid = false;
    bool swapped = false;
};

// a swiglu, or the sigmoid one spelled out as mul(first half, sigmoid(second half)), that is all that reads node j
static mm_glu mm_glu_match(const ggml_cgraph * cgraph, int j) {
    const ggml_tensor * x = cgraph->nodes[j];
    const int           a = ggml_cuda_next_real(cgraph, j);
    if (a >= cgraph->n_nodes || !mm_post_plain(x) || x->ne[0] % 2 != 0 || (x->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return {};
    }
    const ggml_tensor * n = cgraph->nodes[a];
    if (n->op == GGML_OP_GLU) {
        const bool ok = n->src[0] == x && !n->src[1] && ggml_get_op_params_i32(n, 0) == GGML_GLU_OP_SWIGLU && mm_post_plain(n) && ggml_node_get_use_count(cgraph, j) == 1;
        return ok ? mm_glu{ a, false, ggml_get_op_params_i32(n, 1) != 0 } : mm_glu{};
    }
    const int b = ggml_cuda_next_real(cgraph, a), s = ggml_cuda_next_real(cgraph, b), m = ggml_cuda_next_real(cgraph, s);
    if (n->op != GGML_OP_CONT || m >= cgraph->n_nodes || ggml_node_get_use_count(cgraph, j) != 2) {
        return {};
    }
    const ggml_tensor * r = cgraph->nodes[b], * g = cgraph->nodes[s], * out = cgraph->nodes[m];
    auto half_of = [&](const ggml_tensor * c, size_t off) {
        const ggml_tensor * v = c->op == GGML_OP_CONT ? c->src[0] : nullptr;
        return v && v->op == GGML_OP_VIEW && v->src[0] == x && v->ne[0]*2 == x->ne[0] && v->nb[0] == x->nb[0] && ggml_nrows(v) == ggml_nrows(x) && v->nb[1] == x->nb[1] &&
            (const char *) v->data == (const char *) x->data + off;
    };
    if (!half_of(n, 0) || !half_of(r, x->nb[1]/2) || g->op != GGML_OP_UNARY || ggml_get_unary_op(g) != GGML_UNARY_OP_SIGMOID || g->src[0] != r || out->op != GGML_OP_MUL ||
            out->src[0] != n || out->src[1] != g || !mm_post_plain(out)) {
        return {};
    }
    for (int k : { a, b, s }) {
        if (ggml_node_get_use_count(cgraph, k) != 1) {
            return {};
        }
    }
    return { m, true, true };
}

template <typename T, typename D>
static void mm_glu_run(ggml_backend_cuda_context & ctx, const mm_glu & g, const T * t, const ggml_tensor * bias, D * dst, const ggml_tensor * mm) {
    const int     total = (int) (ggml_nelements(mm)/2), half_cols = (int) (mm->ne[0]/2);
    const float * b     = bias ? (const float *) bias->data : nullptr;
    const auto    run   = g.sigmoid ? mm_glu_kernel<true, T, D> : mm_glu_kernel<false, T, D>;
    run<<<(total + 255)/256, 256, 0, ctx.stream()>>>(t, b, dst, total, init_fastdiv_values(half_cols), g.swapped ? half_cols : 0, g.swapped ? 0 : half_cols);
    CUDA_CHECK(cudaGetLastError());
}

int ggml_cuda_try_fuse_mul_mat_post(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    ggml_backend_cuda_context & ctx = *cuda_ctx;
    ggml_tensor *               mm  = cgraph->nodes[i];
    if (!ggml_cuda_mul_mat_is_cublas_f16(ctx, mm)) {
        return 0;
    }

    // mul_mat [bias] and a gated unit, f16 the whole way when another mul_mat takes the result
    if (ctx.narrow_on && i + 1 < cgraph->n_nodes && mm->ne[2]*mm->ne[3] == 1) {
        const ggml_tensor * bias = nullptr;
        int                 end  = i;
        if (cgraph->nodes[i + 1]->op == GGML_OP_ADD && ggml_node_get_use_count(cgraph, i) == 1 && !(mm->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                (bias = mm_post_bias(cgraph->nodes[i + 1], mm))) {
            end = i + 1;
        }
        const mm_glu g = mm_glu_match(cgraph, end);
        if (g.last) {
            ggml_tensor *              out = cgraph->nodes[g.last];
            ggml_cuda_pool_alloc<half> h(ctx.pool(), ggml_nelements(mm));
            const bool                 raw = ggml_cuda_mul_mat_cublas_raw(ctx, mm->src[0], mm->src[1], mm, h.get());
            const float *              f   = (const float *) mm->data;
            const char *               o0  = (const char *) out->data;
            // floats sit in the graph's own memory, which the result may reuse
            const bool clash = !raw && o0 < (const char *) mm->data + ggml_nbytes(mm) && (const char *) mm->data < o0 + ggml_nbytes(out);
            ggml_cuda_pool_alloc<float> copy(ctx.pool());
            if (clash) {
                copy.alloc(ggml_nelements(mm));
                CUDA_CHECK(cudaMemcpyAsync(copy.get(), f, ggml_nbytes(mm), cudaMemcpyDeviceToDevice, ctx.stream()));
                f = copy.get();
            }
            auto run = [&](auto * dst) {
                if (raw) {
                    mm_glu_run(ctx, g, h.get(), bias, dst, mm);
                } else {
                    mm_glu_run(ctx, g, f, bias, dst, mm);
                }
            };
            if (ggml_cuda_narrow_mark(ctx, cgraph, g.last)) {
                run((half *) out->data);
            } else {
                run((float *) out->data);
            }
            return g.last - i;
        }
    }

    // mul_mat plus a cast of it to f16, the f16 is what cublas made in the first place
    if (i + 1 < cgraph->n_nodes) {
        ggml_tensor * cast = cgraph->nodes[i + 1];
        if (cast->op == GGML_OP_CPY && cast->src[0] == mm && cast->type == GGML_TYPE_F16 && ggml_is_contiguous(cast) &&
                ggml_are_same_shape(cast, mm)) {
            // the graph may have given the input's memory to the cast already, a narrow input is read from right there
            const ggml_tensor *        in = mm->src[1];
            ggml_cuda_pool_alloc<half> side(ctx.pool());
            const bool clash = ctx.narrow.count(in) && (const char *) in->data < (const char *) cast->data + ggml_nbytes(cast) &&
                (const char *) cast->data < (const char *) in->data + ggml_nbytes(in);
            half *     raw   = clash ? side.alloc(ggml_nelements(mm)) : (half *) cast->data;
            if (ggml_cuda_mul_mat_cublas_raw(ctx, mm->src[0], in, mm, raw)) {
                if (clash) {
                    CUDA_CHECK(cudaMemcpyAsync(cast->data, raw, ggml_nbytes(cast), cudaMemcpyDeviceToDevice, ctx.stream()));
                }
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
