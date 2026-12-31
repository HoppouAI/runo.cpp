#include "axial.cuh"
#include "ggml-axial.h"
#include "ggml-impl.h"
#include "axial-kernels.cuh"

static_assert(AX_ZERO == GGML_AXIAL_ZERO, "zero points differ");

// rows handled at once, sets how much scratch memory a block takes
static constexpr int AX_SLICE = 52000;

bool ggml_cuda_axial_block_supported(int device, const ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[device].cc;
    return GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_AMPERE && dst->src[0]->ne[0] <= 512;
}

struct ax_block {
    const char *      pack;
    ggml_axial_layout at;
    const float *     turn;
    const half *      bias;
    int               K, H, S, parts;

    template <typename T> const T * get(size_t off) const { return (const T *) (pack + off); }
};

template <int mode>
static void ax_rows(const ax_block & b, cudaStream_t stream, float * x, const ax_map & map, const half * add, const float * mul, void * out, float * scale, float * gate, int rows) {
    auto run = [&](auto kernel) {
        kernel<<<(rows + 7)/8, 256, 0, stream>>>(x, map, add, mul, out, scale, b.get<float>(b.at.gate_w), b.get<float>(b.at.gate_b), gate, b.H, rows);
    };
    switch (b.K/128) {
        case 1: run(ax_row_kernel<1, mode>); break;
        case 2: run(ax_row_kernel<2, mode>); break;
        case 3: run(ax_row_kernel<3, mode>); break;
        case 4: run(ax_row_kernel<4, mode>); break;
        default: GGML_ABORT("fatal error");
    }
}

static void ax_slice(ggml_backend_cuda_context & ctx, const ax_block & b, char * mem, float * x, const ax_map & map, int n) {
    static constexpr int WQ = 8;
    cudaStream_t stream = ctx.stream();
    const int     rows = n*b.S, K = b.K, wide = 4*K, inner = b.H*AX_HEAD;
    const int64_t N    = rows;

    int8_t *  x8    = (int8_t *) mem;
    float *   scale = (float *) (mem + GGML_PAD(N*K, 256));
    float *   aux   = scale + GGML_PAD(N, 64);
    half *    h     = (half *) (aux + GGML_PAD(N*MAX(b.H, wide/AX_COLS), 64));
    char *    big   = (char *) (h + GGML_PAD(N*K, 128));
    half *    done  = nullptr;

    if (b.parts & GGML_AXIAL_ATTN) {
        half * qkv = (half *) big, * a = qkv + N*3*inner;
        ax_rows<AX_ROW_GATE>(b, stream, x, map, nullptr, b.get<float>(b.at.an), h, nullptr, aux, rows);
        ax_qkv_kernel<2, 4><<<dim3(3*inner/AX_COLS, (rows + 127)/128), 128, 32768, stream>>>(h, b.get<half>(b.at.qkv), b.turn, qkv, 2*inner, b.S, K, 3*inner, rows);
        const dim3    grid((b.S + WQ*16 - 1)/(WQ*16), b.H, n);
        const float * gain = b.get<float>(b.at.gain);
        if (b.bias) {
            ax_attn_kernel<WQ, true><<<grid, WQ*32, 32768, stream>>>(qkv, b.bias, gain, aux, a, b.S, b.H);
        } else {
            ax_attn_kernel<WQ, false><<<grid, WQ*32, 32768, stream>>>(qkv, nullptr, gain, aux, a, b.S, b.H);
        }
        CUDA_CHECK(cudaGetLastError());
        const half one = __float2half(1.0f), zero = __float2half(0.0f);
        cublasHandle_t cublas = ctx.cublas_handle();
        CUBLAS_CHECK(cublasSetStream(cublas, stream));
        CUBLAS_CHECK(cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, K, rows, inner, &one, b.get<half>(b.at.out), CUDA_R_16F, inner, a, CUDA_R_16F, inner,
            &zero, h, CUDA_R_16F, K, CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        done = h;
    }
    if (b.parts & GGML_AXIAL_FF) {
        uint8_t * mid = (uint8_t *) big;
        ax_rows<0>(b, stream, x, map, done, b.get<float>(b.at.fn), x8, scale, nullptr, rows);
        ax_up_kernel<2, 3><<<dim3(wide/AX_COLS, (rows + 95)/96), 128, 28672, stream>>>(x8, scale, b.get<int8_t>(b.at.up), b.get<float>(b.at.up_s), b.get<float>(b.at.up_b),
            mid, aux, K, wide, rows);
        ax_down_kernel<2, 2><<<dim3(K/AX_COLS, (rows + 63)/64), 128, 24576, stream>>>(mid, aux, b.get<int8_t>(b.at.down), b.get<float>(b.at.down_s), b.get<float>(b.at.down_b),
            h, wide, K, rows);
        ax_rows<AX_ROW_FINAL>(b, stream, x, map, h, b.get<float>(b.at.norm), nullptr, nullptr, nullptr, rows);
    } else {
        ax_rows<AX_ROW_ADD>(b, stream, x, map, done, nullptr, nullptr, nullptr, nullptr, rows);
    }
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_op_axial_block(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * x = dst->src[0], * bias = dst->src[3];
    ax_block b;
    b.K     = (int) x->ne[0];
    b.H     = ggml_get_op_params_i32(dst, 0);
    b.S     = ggml_get_op_params_i32(dst, 1);
    b.parts = ggml_get_op_params_i32(dst, 5);
    b.pack  = (const char *) dst->src[1]->data;
    b.at    = ggml_axial_layout_of(b.K, b.H);
    b.turn  = (const float *) dst->src[2]->data;
    b.bias  = bias ? (const half *) bias->data : nullptr;

    const int     n = ggml_get_op_params_i32(dst, 2), each = MIN(n, MAX(1, AX_SLICE/b.S));
    const ax_map  map = { b.S, ggml_get_op_params_i32(dst, 3), ggml_get_op_params_i32(dst, 4) };
    const int64_t N = (int64_t) each*b.S, inner = b.H*AX_HEAD;
    const bool    attn = b.parts & GGML_AXIAL_ATTN;
    const size_t  bytes = N*(b.K + 4 + 4*MAX(b.H, 4*b.K/AX_COLS) + 2*b.K + MAX(attn ? 8*inner : 0, 4*b.K)) + 4096;

    ggml_cuda_pool_alloc<char> mem(ctx.pool(), bytes);
    char * base = (char *) GGML_PAD((uintptr_t) mem.get(), 256);
    for (int i = 0; i < n; i += each) {
        ax_slice(ctx, b, base, (float *) dst->data + (int64_t) i*map.seq*b.K, map, MIN(each, n - i));
    }
}
