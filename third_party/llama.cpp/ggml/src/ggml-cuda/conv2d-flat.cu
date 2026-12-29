#include "conv2d-flat.cuh"
#include "convert.cuh"
#include "ggml-impl.h"
#include "mul-mat-post.cuh"
#include "narrow.cuh"

// positions per mul_mat, keeps the unfolded copy of the input small
static constexpr int CV_STEP = 16384;

struct cv_input {
    const char * data;
    int64_t      sw, sh, sc;
    int          W, H, C;
};

// the 3x3 neighborhood of every position, [kx, ky, channel, position], lanes follow whatever is packed in the input
template <bool planes>
static __global__ void cv_unfold_kernel(const cv_input x, half * dst, const int p0, const int n) {
    const int a = blockIdx.x*32 + threadIdx.x % 32, b = blockIdx.y*(blockDim.x/32) + threadIdx.x/32;
    const int pos = planes ? a : b, c = planes ? b : a;
    if (pos >= n || c >= x.C) {
        return;
    }
    const int    h = (p0 + pos)/x.W, w = p0 + pos - h*x.W;
    const char * s = x.data + c*x.sc;
    half *       d = dst + ((int64_t) pos*x.C + c)*9;
#pragma unroll
    for (int k = 0; k < 9; k++) {
        const int iw = w + k % 3 - 1, ih = h + k/3 - 1;
        d[k] = iw >= 0 && iw < x.W && ih >= 0 && ih < x.H ? __float2half(*(const float *) (s + iw*x.sw + ih*x.sh)) : __float2half(0.0f);
    }
}

template <typename T>
static __global__ void cv_bias_kernel(const T * y, const float * bias, float * dst, const int total, const uint3 nc) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < total) {
        dst[i] = ggml_cuda_cast<float>(y[i]) + bias[fastmodulo((uint32_t) i, nc)];
    }
}

// one row per output channel and kernel cell, cells together or channels together
static __global__ void cv_turn_kernel(const half * w, half * dst, const int cin, const int cout, const bool cells) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= cin*cout*9) {
        return;
    }
    const int ci = i % cin, r = i/cin, o = cells ? r/9 : r % cout, k = cells ? r % 9 : r/cout;
    dst[i] = w[((int64_t) o*cin + ci)*9 + k];
}

// same as below with the channels packed, y covers the rows from h0 on
template <typename T>
static __global__ void cv_fold_packed_kernel(const T * y, const float * bias, float * dst, const int W, const int H, const int h0, const int first, const int total,
        const int cout, const uint3 nc) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= total) {
        return;
    }
    const int p = (int) fastdiv((uint32_t) i, nc), c = i - p*cout, h = (first + p)/W, w = first + p - h*W;
    float     s = bias[c];
#pragma unroll
    for (int k = 0; k < 9; k++) {
        const int iw = w + k % 3 - 1, ih = h + k/3 - 1;
        if (iw >= 0 && iw < W && ih >= 0 && ih < H) {
            s += ggml_cuda_cast<float>(y[(((int64_t) (ih - h0)*W + iw)*9 + k)*cout + c]);
        }
    }
    dst[i] = s;
}

// y holds one plane per output channel and kernel cell, each output sample picks its nine up again
template <typename T>
static __global__ void cv_fold_kernel(const T * y, const float * bias, float * dst, const int W, const int H, const int skip, const int n, const int cout) {
    const int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x, plane = (int64_t) W*n;
    if (i >= plane*cout) {
        return;
    }
    const int c = (int) (i/plane), p = (int) (i - c*plane), h = p/W + skip, w = p % W;
    float     s = bias[c];
#pragma unroll
    for (int k = 0; k < 9; k++) {
        const int iw = w + k % 3 - 1, ih = h + k/3 - 1;
        if (iw >= 0 && iw < W && ih >= 0 && ih < H) {
            s += ggml_cuda_cast<float>(y[(int64_t) (c*9 + k)*W*H + (int64_t) ih*W + iw]);
        }
    }
    dst[i] = s;
}

static ggml_tensor cv_matrix(ggml_type type, void * data, int64_t n0, int64_t n1, ggml_backend_buffer_t buffer) {
    ggml_tensor t = {};
    t.type   = type;
    t.data   = data;
    t.buffer = buffer;
    t.ne[0]  = n0;
    t.ne[1]  = n1;
    t.ne[2]  = t.ne[3] = 1;
    t.nb[0]  = ggml_type_size(type);
    t.nb[1]  = t.nb[0]*n0;
    t.nb[2]  = t.nb[3] = t.nb[1]*n1;
    return t;
}

static bool cv_single(const ggml_cgraph * cgraph, int i) {
    return ggml_node_get_use_count(cgraph, i) == 1 && !(cgraph->nodes[i]->flags & GGML_TENSOR_FLAG_OUTPUT);
}

int ggml_cuda_try_fuse_conv2d_flat(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i) {
    int                 at = i;
    const ggml_tensor * x  = nullptr;
    if (!ctx.narrow_on) {
        return 0;
    }
    if (cgraph->nodes[i]->op == GGML_OP_CONT) {
        at = ggml_cuda_next_real(cgraph, i);
        if (at >= cgraph->n_nodes || cgraph->nodes[at]->op != GGML_OP_CONV_2D || cgraph->nodes[at]->src[1] != cgraph->nodes[i] || !cv_single(cgraph, i)) {
            return 0;
        }
        x = cgraph->nodes[i]->src[0];
    } else {
        x = cgraph->nodes[at]->src[1];
    }
    const int ia = ggml_cuda_next_real(cgraph, at), last = ggml_cuda_next_real(cgraph, ia);
    if (last >= cgraph->n_nodes || !cv_single(cgraph, at) || !cv_single(cgraph, ia)) {
        return 0;
    }
    const ggml_tensor * conv = cgraph->nodes[at], * add = cgraph->nodes[ia], * w = conv->src[0], * bias = add->src[1];
    ggml_tensor *       out  = cgraph->nodes[last];
    const int32_t       want[] = { 1, 1, 1, 1, 1, 1 };
    if (memcmp(conv->op_params, want, sizeof(want)) != 0 || w->type != GGML_TYPE_F16 || w->ne[0] != 3 || w->ne[1] != 3 || !ggml_is_contiguous(w) || x->type != GGML_TYPE_F32 ||
            x->ne[3] != 1 || add->op != GGML_OP_ADD || add->src[0] != conv || bias->type != GGML_TYPE_F32 || !ggml_is_contiguous(bias) || bias->ne[2] != conv->ne[2] ||
            ggml_nelements(bias) != conv->ne[2] || out->op != GGML_OP_CONT || out->type != GGML_TYPE_F32) {
        return 0;
    }
    const ggml_tensor * v = out->src[0];
    const int     W = (int) x->ne[0], H = (int) x->ne[1], cin = (int) x->ne[2], cout = (int) conv->ne[2];
    const size_t  row = (size_t) W*sizeof(float), plane = row*H;
    const int64_t off_bytes = (const char *) v->data - (const char *) add->data;
    if (v->view_src != add || off_bytes < 0 || off_bytes % row != 0 || v->ne[3] != 1 || conv->ne[3] != 1) {
        return 0;
    }
    const int  skip   = (int) (off_bytes/row);
    const bool packed = v->ne[0] == cout && v->ne[1] == W && v->nb[0] == plane && v->nb[1] == sizeof(float) && v->nb[2] == row;
    const bool flat   = v->ne[2] == cout && v->ne[0] == W && v->nb[0] == sizeof(float) && v->nb[1] == row && v->nb[2] == plane;
    const int  n      = (int) (packed ? v->ne[2] : v->ne[1]);
    if ((!packed && !flat) || skip + n > H || (flat && (x->nb[2] != sizeof(float) || x->nb[0] != sizeof(float)*cin || x->nb[1] != x->nb[0]*W))) {
        return 0;
    }

    cudaStream_t stream = ctx.stream();
    const float * b     = (const float *) bias->data;
    // the result may live where the input was, so it goes elsewhere first when they meet
    ggml_cuda_pool_alloc<float> side(ctx.pool());
    float *      dst = (float *) out->data;
    const char * d0  = (const char *) dst, * x0 = (const char *) x->data;
    const bool   clash = packed && d0 < x0 + ggml_nbytes(x) && x0 < d0 + ggml_nbytes(out);
    if (clash) {
        dst = side.alloc(ggml_nelements(out));
    }

    // these write floats instead of f16 out of the mul_mat
    const bool wide = ggml_cuda_info().devices[ctx.device].cc == GGML_CUDA_CC_VOLTA;
    if (packed && cin > cout && x->nb[2] == sizeof(float) && x->nb[0] == sizeof(float)*cin && x->nb[1] == x->nb[0]*W) {
        const int   rows = (std::max)(1, CV_STEP/W), most = (std::min)(H, rows + 2)*W;
        const uint3 nc   = init_fastdiv_values(cout);
        ggml_cuda_pool_alloc<half>  turned(ctx.pool(), (size_t) cin*cout*9), yh(ctx.pool(), wide ? 1 : (size_t) most*cout*9);
        ggml_cuda_pool_alloc<float> yf(ctx.pool(), wide ? (size_t) most*cout*9 : 1);
        cv_turn_kernel<<<(cin*cout*9 + 255)/256, 256, 0, stream>>>((const half *) w->data, turned.get(), cin, cout, false);
        for (int r = 0; r < n; r += rows) {
            const int   m = (std::min)(rows, n - r), h0 = (std::max)(0, skip + r - 1), h1 = (std::min)(H, skip + r + m + 1), total = m*W*cout;
            ggml_tensor a = cv_matrix(GGML_TYPE_F16, turned.get(), cin, (int64_t) cout*9, w->buffer);
            ggml_tensor u = cv_matrix(GGML_TYPE_F32, (void *) (x0 + (int64_t) h0*x->nb[1]), cin, (int64_t) (h1 - h0)*W, w->buffer);
            ggml_tensor y = cv_matrix(GGML_TYPE_F32, yf.get(), (int64_t) cout*9, u.ne[1], w->buffer);
            float *     o = dst + (int64_t) r*W*cout;
            if (ggml_cuda_mul_mat_cublas_raw(ctx, &a, &u, &y, yh.get())) {
                cv_fold_packed_kernel<<<(total + 255)/256, 256, 0, stream>>>(yh.get(), b, o, W, H, h0, (skip + r)*W, total, cout, nc);
            } else {
                cv_fold_packed_kernel<<<(total + 255)/256, 256, 0, stream>>>(yf.get(), b, o, W, H, h0, (skip + r)*W, total, cout, nc);
            }
        }
    } else if (flat) {
        const int64_t total = (int64_t) W*H;
        ggml_cuda_pool_alloc<half> xh(ctx.pool(), total*cin), turned(ctx.pool(), (size_t) cin*cout*9), yh(ctx.pool(), total*cout*9);
        ggml_get_to_fp16_cuda(GGML_TYPE_F32)(x->data, xh.get(), total*cin, stream);
        cv_turn_kernel<<<(cin*cout*9 + 255)/256, 256, 0, stream>>>((const half *) w->data, turned.get(), cin, cout, true);
        ggml_cuda_pool_alloc<float> yf(ctx.pool());
        ggml_tensor a = cv_matrix(GGML_TYPE_F16, xh.get(), cin, total, w->buffer), k = cv_matrix(GGML_TYPE_F16, turned.get(), cin, (int64_t) cout*9, w->buffer);
        ggml_tensor y = cv_matrix(GGML_TYPE_F32, wide ? (void *) yf.alloc(total*cout*9) : nullptr, total, (int64_t) cout*9, w->buffer);
        const bool  raw    = ggml_cuda_mul_mat_cublas_raw(ctx, &a, &k, &y, yh.get());
        const int   blocks = (int) (((int64_t) W*n*cout + 255)/256);
        if (raw) {
            cv_fold_kernel<<<blocks, 256, 0, stream>>>(yh.get(), b, dst, W, H, skip, n, cout);
        } else {
            cv_fold_kernel<<<blocks, 256, 0, stream>>>((const float *) y.data, b, dst, W, H, skip, n, cout);
        }
    } else {
        const cv_input in = { x0, (int64_t) x->nb[0], (int64_t) x->nb[1], (int64_t) x->nb[2], W, H, cin };
        const bool     planes = x->nb[0] == sizeof(float);
        const int      total = W*n, first = W*skip;
        const uint3    nc = init_fastdiv_values(cout);
        ggml_cuda_pool_alloc<half> un(ctx.pool(), (size_t) (std::min)(total, CV_STEP)*cin*9), yh(ctx.pool(), (size_t) (std::min)(total, CV_STEP)*cout);
        for (int p = 0; p < total; p += CV_STEP) {
            const int  m = (std::min)(CV_STEP, total - p);
            const dim3 grid = planes ? dim3((m + 31)/32, (cin + 7)/8) : dim3((cin + 31)/32, (m + 7)/8);
            if (planes) {
                cv_unfold_kernel<true><<<grid, 256, 0, stream>>>(in, un.get(), first + p, m);
            } else {
                cv_unfold_kernel<false><<<grid, 256, 0, stream>>>(in, un.get(), first + p, m);
            }
            float *     o = dst + (int64_t) p*cout;
            ggml_tensor a = cv_matrix(GGML_TYPE_F16, w->data, (int64_t) cin*9, cout, w->buffer), u = cv_matrix(GGML_TYPE_F16, un.get(), (int64_t) cin*9, m, w->buffer);
            ggml_tensor y = cv_matrix(GGML_TYPE_F32, o, cout, m, w->buffer);
            if (ggml_cuda_mul_mat_cublas_raw(ctx, &a, &u, &y, yh.get())) {
                cv_bias_kernel<<<(m*cout + 255)/256, 256, 0, stream>>>(yh.get(), b, o, m*cout, nc);
            } else {
                cv_bias_kernel<<<(m*cout + 255)/256, 256, 0, stream>>>(o, b, o, m*cout, nc);
            }
        }
    }
    CUDA_CHECK(cudaGetLastError());
    if (clash) {
        CUDA_CHECK(cudaMemcpyAsync(out->data, dst, ggml_nbytes(out), cudaMemcpyDeviceToDevice, stream));
    }
    return last - i;
}
