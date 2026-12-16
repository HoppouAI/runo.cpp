#pragma once
// bs-roformer.h: band split roformer source separation (uvr / msst checkpoints) via ggml

#include "backend.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "gguf-weights.h"
#include "progress.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#ifndef M_PI
#    define M_PI 3.14159265358979323846
#endif

#define BSR_MAX_DEPTH  32
#define BSR_MAX_GROUPS 64
#define BSR_MAX_STEMS  64

struct BSRConfig {
    int dim, depth, heads, dim_head, channels, mlp_hidden;
    int n_fft, hop, sample_rate, chunk_size, num_overlap;
    int n_bins, n_feat;
    std::vector<int>         bands;
    std::vector<std::string> stems;
    std::string              secondary;
    std::string              name;
};

struct BSRGroup {
    int size, first, count, in, feat_off;
};

struct BSRBlock {
    ggml_tensor *attn_norm, *qkv, *gate, *gate_b, *out;
    ggml_tensor *ff_norm, *ff_up, *ff_up_b, *ff_down, *ff_down_b;
};

struct BSRMask {
    ggml_tensor *w1, *b1, *w2, *b2;
};

struct BSRModel {
    BSRConfig             cfg;
    std::vector<BSRGroup> groups;
    BSRBlock              time[BSR_MAX_DEPTH], freq[BSR_MAX_DEPTH];
    ggml_tensor *         final_norm;
    ggml_tensor *         bs_gamma[BSR_MAX_GROUPS], *bs_w[BSR_MAX_GROUPS], *bs_b[BSR_MAX_GROUPS];
    BSRMask               me[BSR_MAX_STEMS][BSR_MAX_GROUPS];
    std::vector<float>    window;

    // per chunk buffers kept between chunks, fresh gigabytes every chunk cost more than the math
    std::vector<std::vector<float>> raw, masked;

    ggml_backend_t       backend;
    ggml_backend_t       cpu_backend;
    ggml_backend_sched_t sched;
    WeightCtx            wctx;
};

static bool bsr_read_config(const GGUFModel & gf, BSRConfig & c) {
    c.dim         = (int) gf_get_u32(gf, "bsr.dim");
    c.depth       = (int) gf_get_u32(gf, "bsr.depth");
    c.heads       = (int) gf_get_u32(gf, "bsr.heads");
    c.dim_head    = (int) gf_get_u32(gf, "bsr.dim_head");
    c.channels    = (int) gf_get_u32(gf, "bsr.channels");
    c.mlp_hidden  = (int) gf_get_u32(gf, "bsr.mlp_hidden");
    c.n_fft       = (int) gf_get_u32(gf, "bsr.n_fft");
    c.hop         = (int) gf_get_u32(gf, "bsr.hop");
    c.sample_rate = (int) gf_get_u32(gf, "bsr.sample_rate");
    c.num_overlap = (std::max)(1, (int) gf_get_u32(gf, "bsr.num_overlap"));
    c.chunk_size  = (int) gf_get_u32(gf, "bsr.chunk_size");
    if (!c.chunk_size) {
        c.chunk_size = c.hop * ((int) gf_get_u32(gf, "bsr.chunk_frames") - 1);
    }
    c.secondary = gf_get_str(gf, "bsr.secondary");
    c.name      = gf_get_str(gf, "general.name");

    int64_t kb = gguf_find_key(gf.gguf, "bsr.bands");
    int64_t ks = gguf_find_key(gf.gguf, "bsr.stems");
    if (kb < 0 || ks < 0) {
        fprintf(stderr, "[BSR] FATAL: missing bsr.bands or bsr.stems\n");
        return false;
    }
    size_t          nb = gguf_get_arr_n(gf.gguf, kb);
    enum gguf_type  bt = gguf_get_arr_type(gf.gguf, kb);
    const void *    bd = gguf_get_arr_data(gf.gguf, kb);
    for (size_t i = 0; i < nb; i++) {
        c.bands.push_back(bt == GGUF_TYPE_INT32 ? ((const int32_t *) bd)[i] : (int) ((const uint32_t *) bd)[i]);
    }
    for (size_t i = 0; i < gguf_get_arr_n(gf.gguf, ks); i++) {
        c.stems.push_back(gguf_get_arr_str(gf.gguf, ks, i));
    }

    int sum = 0;
    for (int b : c.bands) {
        sum += b;
    }
    c.n_bins = c.n_fft / 2 + 1;
    c.n_feat = c.n_bins * c.channels * 2;
    if (sum != c.n_bins || c.depth > BSR_MAX_DEPTH || (int) c.stems.size() > BSR_MAX_STEMS || c.stems.empty()) {
        fprintf(stderr, "[BSR] FATAL: bad config (bands sum %d vs %d bins, depth %d, %zu stems)\n", sum, c.n_bins,
                c.depth, c.stems.size());
        return false;
    }
    return true;
}

static bool bsr_load(BSRModel * m, const char * path) {
    *m = {};
    GGUFModel gf;
    if (!gf_load(&gf, path)) {
        return false;
    }
    if (strcmp(gf_get_str(gf, "general.architecture"), "bs-roformer") != 0 || !bsr_read_config(gf, m->cfg)) {
        fprintf(stderr, "[BSR] FATAL: %s is not a bs-roformer gguf\n", path);
        gf_close(&gf);
        return false;
    }
    BSRConfig & c = m->cfg;

    int feat = 0;
    for (int i = 0; i < (int) c.bands.size(); i++) {
        int in = c.bands[i] * c.channels * 2;
        if (!m->groups.empty() && m->groups.back().size == c.bands[i]) {
            m->groups.back().count++;
        } else {
            m->groups.push_back({ c.bands[i], i, 1, in, feat });
        }
        feat += in;
    }
    if ((int) m->groups.size() > BSR_MAX_GROUPS) {
        gf_close(&gf);
        return false;
    }

    BackendPair bp = backend_init("BSRoformer");
    m->backend     = bp.backend;
    m->cpu_backend = bp.cpu_backend;
    m->sched       = backend_sched_new(bp, 16384);

    int n_groups = (int) m->groups.size();
    int n_stems  = (int) c.stems.size();
    wctx_init(&m->wctx, c.depth * 2 * 10 + 1 + n_groups * 3 + n_stems * n_groups * 4 + 8);

    auto ld = [&](const std::string & n, bool big) {
        return big ? gf_load_tensor(&m->wctx, gf, n) : gf_load_tensor_f32(&m->wctx, gf, n);
    };
    for (int i = 0; i < c.depth; i++) {
        for (int j = 0; j < 2; j++) {
            BSRBlock &  b = j == 0 ? m->time[i] : m->freq[i];
            std::string p = "blk." + std::to_string(i) + (j == 0 ? ".t." : ".f.");
            b.attn_norm   = ld(p + "attn_norm", false);
            b.qkv         = ld(p + "qkv", true);
            b.gate        = ld(p + "gate", false);
            b.gate_b      = ld(p + "gate_b", false);
            b.out         = ld(p + "out", true);
            b.ff_norm     = ld(p + "ff_norm", false);
            b.ff_up       = ld(p + "ff_up", true);
            b.ff_up_b     = ld(p + "ff_up_b", false);
            b.ff_down     = ld(p + "ff_down", true);
            b.ff_down_b   = ld(p + "ff_down_b", false);
        }
    }
    m->final_norm = ld("final_norm", false);
    for (int g = 0; g < n_groups; g++) {
        std::string p = "bs." + std::to_string(g) + ".";
        m->bs_gamma[g] = ld(p + "gamma", false);
        m->bs_w[g]     = ld(p + "w", true);
        m->bs_b[g]     = ld(p + "b", false);
        for (int s = 0; s < n_stems; s++) {
            std::string q = "me." + std::to_string(s) + "." + std::to_string(g) + ".";
            m->me[s][g]   = { ld(q + "w1", true), ld(q + "b1", false), ld(q + "w2", true), ld(q + "b2", false) };
        }
    }
    bool ok = wctx_alloc(&m->wctx, m->backend);
    gf_close(&gf);
    if (!ok) {
        return false;
    }

    m->window.resize(c.n_fft);
    for (int i = 0; i < c.n_fft; i++) {
        m->window[i] = (float) (0.5 - 0.5 * cos(2.0 * M_PI * i / c.n_fft));
    }
    fprintf(stderr, "[BSR] %s: dim %d, depth %d, %zu bands in %d groups, stems %d, %d Hz, hop %d, chunk %d\n",
            c.name.c_str(), c.dim, c.depth, c.bands.size(), n_groups, n_stems, c.sample_rate, c.hop, c.chunk_size);
    return true;
}

static void bsr_free(BSRModel * m) {
    if (m->sched) {
        ggml_backend_sched_free(m->sched);
    }
    wctx_free(&m->wctx);
    if (m->backend) {
        backend_release(m->backend, m->cpu_backend);
    }
    *m = {};
}

static size_t bsr_weight_bytes(const BSRModel * m) {
    return m->wctx.buffer ? ggml_backend_buffer_get_size(m->wctx.buffer) : 0;
}

// fft

struct BSRFFT {
    int                               n = 0;
    std::vector<int>                  rev;
    std::vector<std::complex<float>> tw;

    void init(int size) {
        n = size;
        rev.assign(n, 0);
        int bits = 0;
        while ((1 << bits) < n) {
            bits++;
        }
        for (int i = 0; i < n; i++) {
            int r = 0;
            for (int b = 0; b < bits; b++) {
                r |= ((i >> b) & 1) << (bits - 1 - b);
            }
            rev[i] = r;
        }
        tw.resize(n / 2);
        for (int i = 0; i < n / 2; i++) {
            double a = -2.0 * M_PI * i / n;
            tw[i]    = { (float) cos(a), (float) sin(a) };
        }
    }

    void run(std::complex<float> * a, bool inverse) const {
        for (int i = 0; i < n; i++) {
            if (i < rev[i]) {
                std::swap(a[i], a[rev[i]]);
            }
        }
        for (int len = 2; len <= n; len <<= 1) {
            int half = len >> 1, stride = n / len;
            for (int i = 0; i < n; i += len) {
                for (int j = 0; j < half; j++) {
                    std::complex<float> w = tw[j * stride];
                    if (inverse) {
                        w = std::conj(w);
                    }
                    std::complex<float> u = a[i + j], v = a[i + j + half] * w;
                    a[i + j]              = u + v;
                    a[i + j + half]       = u - v;
                }
            }
        }
    }
};

template <typename F> static void bsr_parallel(int n, F fn) {
    int nt = (std::max)(1, (std::min)((int) std::thread::hardware_concurrency(), 16));
    nt     = (std::min)(nt, (std::max)(1, n / 32));
    if (nt <= 1) {
        fn(0, n);
        return;
    }
    std::vector<std::thread> th;
    int                      per = (n + nt - 1) / nt;
    for (int t = 0; t < nt; t++) {
        int a = t * per, b = (std::min)(n, a + per);
        if (a < b) {
            th.emplace_back(fn, a, b);
        }
    }
    for (auto & t : th) {
        t.join();
    }
}

// stft of one chunk: in planar [ch][len], out frames x (bins, ch, re/im), torch center=True reflect
static void bsr_stft(const BSRModel * m, const BSRFFT & fft, const float * in, int len, int frames, float * spec) {
    const BSRConfig & c    = m->cfg;
    int               N    = c.n_fft, half = N / 2, nb = c.n_bins, C = c.channels;
    auto              refl = [len](int p) {
        if (p < 0) {
            p = -p;
        }
        if (p >= len) {
            p = 2 * (len - 1) - p;
        }
        return (std::min)((std::max)(p, 0), len - 1);
    };
    bsr_parallel(frames, [&](int t0, int t1) {
        std::vector<std::complex<float>> z(N);
        for (int t = t0; t < t1; t++) {
            int start = t * c.hop - half;
            for (int i = 0; i < N; i++) {
                int   p = refl(start + i);
                float w = m->window[i];
                z[i]    = { in[p] * w, C > 1 ? in[len + p] * w : 0.0f };
            }
            fft.run(z.data(), false);
            float * o = spec + (size_t) t * c.n_feat;
            for (int k = 0; k < nb; k++) {
                std::complex<float> a = z[k], b = std::conj(z[(N - k) % N]);
                std::complex<float> l = (a + b) * 0.5f;
                o[(k * C) * 2]        = l.real();
                o[(k * C) * 2 + 1]    = l.imag();
                if (C > 1) {
                    std::complex<float> r = (a - b) * std::complex<float>(0.0f, -0.5f);
                    o[(k * C + 1) * 2]     = r.real();
                    o[(k * C + 1) * 2 + 1] = r.imag();
                }
            }
        }
    });
}

// istft to planar [ch][hop*(frames-1)], matches torch.istft center=True without length
static void bsr_istft(const BSRModel * m, const BSRFFT & fft, const float * spec, int frames, float * out) {
    const BSRConfig & c = m->cfg;
    int               N = c.n_fft, nb = c.n_bins, C = c.channels, hop = c.hop;
    static thread_local std::vector<float> frame_tl;
    std::vector<float> &                   frame = frame_tl;
    frame.resize((size_t) frames * N * 2);
    bsr_parallel(frames, [&](int t0, int t1) {
        std::vector<std::complex<float>> z(N);
        for (int t = t0; t < t1; t++) {
            const float * s = spec + (size_t) t * c.n_feat;
            for (int k = 0; k < nb; k++) {
                bool                edge = k == 0 || k == N / 2;
                std::complex<float> l(s[(k * C) * 2], edge ? 0.0f : s[(k * C) * 2 + 1]);
                std::complex<float> r = C > 1 ? std::complex<float>(s[(k * C + 1) * 2], edge ? 0.0f : s[(k * C + 1) * 2 + 1]) :
                                                std::complex<float>(0.0f, 0.0f);
                z[k]                  = l + std::complex<float>(0.0f, 1.0f) * r;
                if (!edge) {
                    z[N - k] = std::conj(l) + std::complex<float>(0.0f, 1.0f) * std::conj(r);
                }
            }
            fft.run(z.data(), true);
            float * f = frame.data() + (size_t) t * N * 2;
            for (int i = 0; i < N; i++) {
                float w      = m->window[i] / (float) N;
                f[i]         = z[i].real() * w;
                f[N + i]     = z[i].imag() * w;
            }
        }
    });
    int                                    len = hop * (frames - 1), full = N + len;
    static thread_local std::vector<float> env, acc;
    env.assign(full, 0.0f);
    acc.assign((size_t) full * 2, 0.0f);
    for (int t = 0; t < frames; t++) {
        const float * f = frame.data() + (size_t) t * N * 2;
        int           o = t * hop;
        for (int i = 0; i < N; i++) {
            acc[o + i] += f[i];
            acc[full + o + i] += f[N + i];
            env[o + i] += m->window[i] * m->window[i];
        }
    }
    for (int ch = 0; ch < C; ch++) {
        for (int n = 0; n < len; n++) {
            float e          = env[n + N / 2];
            out[ch * len + n] = e > 1e-11f ? acc[ch * full + n + N / 2] / e : 0.0f;
        }
    }
}

// graph

static ggml_tensor * bsr_norm(ggml_context * ctx, ggml_tensor * x, ggml_tensor * g) {
    return ggml_mul(ctx, ggml_rms_norm(ctx, x, 1e-24f), g);
}

// one attention + ff layer on x [dim, S, B], sequences of S batched over B
static ggml_tensor * bsr_transformer(ggml_context * ctx, const BSRConfig & c, const BSRBlock & b, ggml_tensor * x,
                                     ggml_tensor * pos, int S, int B) {
    int D = c.dim_head, H = c.heads, inner = D * H;

    ggml_tensor * xn  = bsr_norm(ctx, x, b.attn_norm);
    ggml_tensor * qkv = ggml_mul_mat(ctx, b.qkv, xn);
    auto          head = [&](int i, bool rope) {
        ggml_tensor * t = ggml_view_4d(ctx, qkv, D, H, S, B, (size_t) D * sizeof(float), qkv->nb[1], qkv->nb[2],
                                                (size_t) i * inner * sizeof(float));
        if (rope) {
            t = ggml_rope_ext(ctx, t, pos, NULL, D, 0, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        }
        return ggml_permute(ctx, t, 0, 2, 1, 3);
    };
    ggml_tensor * q = head(0, true);
    ggml_tensor * k = ggml_cast(ctx, head(1, true), GGML_TYPE_F16);
    ggml_tensor * v = ggml_cast(ctx, head(2, false), GGML_TYPE_F16);

    ggml_tensor * attn = ggml_flash_attn_ext(ctx, q, k, v, NULL, 1.0f / sqrtf((float) D), 0.0f, 0.0f);
    ggml_prec_set_acc(attn, GGML_PREC_F32);

    ggml_tensor * gates = ggml_sigmoid(ctx, ggml_add(ctx, ggml_mul_mat(ctx, b.gate, xn), b.gate_b));
    attn                = ggml_mul(ctx, attn, ggml_reshape_4d(ctx, gates, 1, H, S, B));
    attn                = ggml_reshape_3d(ctx, attn, inner, S, B);
    x                   = ggml_add(ctx, x, ggml_mul_mat(ctx, b.out, attn));

    ggml_tensor * h = bsr_norm(ctx, x, b.ff_norm);
    h               = ggml_gelu_erf(ctx, ggml_add(ctx, ggml_mul_mat(ctx, b.ff_up, h), b.ff_up_b));
    h               = ggml_add(ctx, ggml_mul_mat(ctx, b.ff_down, h), b.ff_down_b);
    return ggml_add(ctx, x, h);
}

// runs the network on one chunk: spec frames x n_feat in, m->masked gets spec times mask, frames x n_feat per stem
static bool bsr_run_masks(BSRModel * m, const float * spec, int T) {
    const BSRConfig & c  = m->cfg;
    int               F  = (int) c.bands.size(), dim = c.dim, n_stems = (int) c.stems.size();
    int               ng = (int) m->groups.size();

    size_t        ctx_size = 16384 * ggml_tensor_overhead() + ggml_graph_overhead_custom(16384, false);
    ggml_context * ctx     = ggml_init({ ctx_size, NULL, true });
    ggml_cgraph *  gf      = ggml_new_graph_custom(ctx, 16384, false);

    // input grouped as [group][band][t][in] so every band slice is contiguous
    ggml_tensor * x_in = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, (int64_t) c.n_feat * T);
    ggml_set_input(x_in);
    ggml_tensor * pos_t = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, T);
    ggml_tensor * pos_f = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, F);
    ggml_set_input(pos_t);
    ggml_set_input(pos_f);

    ggml_tensor * x = NULL;
    for (int g = 0; g < ng; g++) {
        const BSRGroup & G  = m->groups[g];
        ggml_tensor *    v  = ggml_view_3d(ctx, x_in, G.in, T, G.count, (size_t) G.in * sizeof(float),
                                           (size_t) G.in * T * sizeof(float), (size_t) G.feat_off * T * sizeof(float));
        v                   = ggml_mul(ctx, ggml_rms_norm(ctx, v, 1e-24f), ggml_reshape_3d(ctx, m->bs_gamma[g], G.in, 1, G.count));
        ggml_tensor * h     = ggml_mul_mat(ctx, m->bs_w[g], v);
        h                   = ggml_add(ctx, h, ggml_reshape_3d(ctx, m->bs_b[g], dim, 1, G.count));
        x                   = x ? ggml_concat(ctx, x, h, 2) : h;
    }

    for (int i = 0; i < c.depth; i++) {
        x = bsr_transformer(ctx, c, m->time[i], x, pos_t, T, F);
        x = ggml_cont(ctx, ggml_permute(ctx, x, 0, 2, 1, 3));
        x = bsr_transformer(ctx, c, m->freq[i], x, pos_f, F, T);
        x = ggml_cont(ctx, ggml_permute(ctx, x, 0, 2, 1, 3));
    }
    x = bsr_norm(ctx, x, m->final_norm);

    std::vector<ggml_tensor *> outs;
    for (int s = 0; s < n_stems; s++) {
        for (int g = 0; g < ng; g++) {
            const BSRGroup & G  = m->groups[g];
            const BSRMask &  me = m->me[s][g];
            ggml_tensor *    xv = ggml_view_3d(ctx, x, dim, T, G.count, x->nb[1], x->nb[2], (size_t) G.first * x->nb[2]);
            ggml_tensor *    h  = ggml_mul_mat(ctx, me.w1, xv);
            h                   = ggml_tanh(ctx, ggml_add(ctx, h, ggml_reshape_3d(ctx, me.b1, c.mlp_hidden, 1, G.count)));
            h                   = ggml_mul_mat(ctx, me.w2, h);
            h                   = ggml_add(ctx, h, ggml_reshape_3d(ctx, me.b2, G.in * 2, 1, G.count));
            ggml_tensor * a     = ggml_view_3d(ctx, h, G.in, T, G.count, h->nb[1], h->nb[2], 0);
            ggml_tensor * gt    = ggml_view_3d(ctx, h, G.in, T, G.count, h->nb[1], h->nb[2], (size_t) G.in * sizeof(float));
            ggml_tensor * o     = ggml_mul(ctx, a, ggml_sigmoid(ctx, ggml_cont(ctx, gt)));
            ggml_set_output(o);
            ggml_build_forward_expand(gf, o);
            outs.push_back(o);
        }
    }

    if (!ggml_backend_sched_alloc_graph(m->sched, gf)) {
        fprintf(stderr, "[BSR] FATAL: failed to allocate graph (%d frames)\n", T);
        ggml_free(ctx);
        return false;
    }

    std::vector<float> buf((size_t) c.n_feat * T);
    std::vector<int>   p((std::max)(T, F));
    for (int g = 0; g < ng; g++) {
        const BSRGroup & G = m->groups[g];
        for (int j = 0; j < G.count; j++) {
            int src = G.feat_off + j * G.in;
            for (int t = 0; t < T; t++) {
                memcpy(&buf[(size_t) G.feat_off * T + ((size_t) j * T + t) * G.in], spec + (size_t) t * c.n_feat + src,
                       G.in * sizeof(float));
            }
        }
    }
    ggml_backend_tensor_set(x_in, buf.data(), 0, buf.size() * sizeof(float));
    for (int i = 0; i < T; i++) {
        p[i] = i;
    }
    ggml_backend_tensor_set(pos_t, p.data(), 0, (size_t) T * sizeof(int));
    ggml_backend_tensor_set(pos_f, p.data(), 0, (size_t) F * sizeof(int));

    ggml_backend_sched_graph_compute(m->sched, gf);

    // reads stay on this thread since not every backend likes parallel gets, the reshuffle and complex multiply run in parallel
    size_t need = (size_t) c.n_feat * T;
    m->raw.resize(n_stems);
    m->masked.resize(n_stems);
    for (int s = 0; s < n_stems; s++) {
        m->raw[s].resize(need);
        m->masked[s].resize(need);
        size_t off = 0;
        for (int g = 0; g < ng; g++) {
            ggml_tensor * o = outs[s * ng + g];
            ggml_backend_tensor_get(o, m->raw[s].data() + off, 0, ggml_nbytes(o));
            off += ggml_nbytes(o) / sizeof(float);
        }
    }
    bsr_parallel(n_stems * T, [&](int i0, int i1) {
        for (int i = i0; i < i1; i++) {
            int           s   = i / T, t = i % T;
            const float * raw = m->raw[s].data();
            const float * sp  = spec + (size_t) t * c.n_feat;
            float *       dst = m->masked[s].data() + (size_t) t * c.n_feat;
            size_t        off = 0;
            for (int g = 0; g < ng; g++) {
                const BSRGroup & G = m->groups[g];
                for (int j = 0; j < G.count; j++) {
                    int           f  = G.feat_off + j * G.in;
                    const float * mk = raw + off + ((size_t) j * T + t) * G.in;
                    for (int k = 0; k < G.in; k += 2) {
                        float ar = sp[f + k], ai = sp[f + k + 1], br = mk[k], bi = mk[k + 1];
                        dst[f + k]     = ar * br - ai * bi;
                        dst[f + k + 1] = ar * bi + ai * br;
                    }
                }
                off += (size_t) G.count * T * G.in;
            }
        }
    });

    ggml_backend_sched_reset(m->sched);
    ggml_free(ctx);
    return true;
}

// chunk length the model runs on, a whole number of hops like the reference
static int bsr_chunk_len(const BSRModel * m) {
    return m->cfg.hop * (m->cfg.chunk_size / m->cfg.hop);
}

// one chunk: in planar [ch][len], out [stem][ch][len]
static bool bsr_run_chunk(BSRModel * m, const BSRFFT & fft, const float * in, int len, float * out) {
    const BSRConfig & c = m->cfg;
    int               T = len / c.hop + 1;
    std::vector<float> spec((size_t) T * c.n_feat);
    bsr_stft(m, fft, in, len, T, spec.data());

    if (!bsr_run_masks(m, spec.data(), T)) {
        return false;
    }
    int                olen = c.hop * (T - 1);
    std::vector<float> tmp((size_t) c.channels * olen);
    for (size_t s = 0; s < c.stems.size(); s++) {
        bsr_istft(m, fft, m->masked[s].data(), T, tmp.data());
        for (int ch = 0; ch < c.channels; ch++) {
            float * o = out + ((size_t) s * c.channels + ch) * len;
            int     n = (std::min)(len, olen);
            memcpy(o, tmp.data() + (size_t) ch * olen, n * sizeof(float));
            std::fill(o + n, o + len, 0.0f);
        }
    }
    return true;
}

// full track at the model rate: mix planar [ch][L], out[stem] planar [ch][L], overlap 0 means the model default
static bool bsr_separate_stems(BSRModel * m, const float * mix, int L, int overlap, std::vector<std::vector<float>> & out,
                               bool (*cancel)(void *) = nullptr, void * cancel_data = nullptr, const char * label = "") {
    const BSRConfig & c  = m->cfg;
    int               CH = c.channels, NS = (int) c.stems.size();
    int               C  = bsr_chunk_len(m);
    int               N  = overlap > 0 ? overlap : c.num_overlap;
    int               step = (std::max)(1, C / N), fade = C / 10, border = C - step;

    bool               padded = L > 2 * border && border > 0;
    int                Lp     = padded ? L + 2 * border : L;
    std::vector<float> x((size_t) CH * Lp);
    for (int ch = 0; ch < CH; ch++) {
        const float * src = mix + (size_t) ch * L;
        float *       dst = x.data() + (size_t) ch * Lp;
        for (int i = 0; i < Lp; i++) {
            int p = padded ? i - border : i;
            if (p < 0) {
                p = -p;
            }
            if (p >= L) {
                p = 2 * (L - 1) - p;
            }
            dst[i] = src[(std::min)((std::max)(p, 0), L - 1)];
        }
    }

    std::vector<float> win(C, 1.0f);
    for (int i = 0; i < fade; i++) {
        float f          = fade > 1 ? (float) i / (float) (fade - 1) : 1.0f;
        win[i]           = f;
        win[C - fade + i] = 1.0f - f;
    }

    BSRFFT fft;
    fft.init(c.n_fft);
    std::vector<std::vector<float>> result(NS, std::vector<float>((size_t) CH * Lp, 0.0f));
    std::vector<float>              counter(Lp, 0.0f);
    std::vector<float> part((size_t) CH * C), res((size_t) NS * CH * C);
    int                total = (Lp + step - 1) / step, done = 0;

    for (int i = 0; i < Lp; i += step) {
        if (cancel && cancel(cancel_data)) {
            return false;
        }
        int  len   = (std::min)(C, Lp - i);
        bool refl  = len > C / 2 + 1;
        for (int ch = 0; ch < CH; ch++) {
            const float * src = x.data() + (size_t) ch * Lp + i;
            float *       dst = part.data() + (size_t) ch * C;
            for (int k = 0; k < C; k++) {
                dst[k] = k < len ? src[k] : (refl ? src[2 * (len - 1) - k] : 0.0f);
            }
        }
        if (!bsr_run_chunk(m, fft, part.data(), C, res.data())) {
            return false;
        }
        bool first = i == 0, last = i + step >= Lp;
        for (int k = 0; k < len; k++) {
            float w = win[k];
            if ((first && k < fade) || (last && k >= C - fade)) {
                w = 1.0f;
            }
            counter[i + k] += w;
            for (int s = 0; s < NS * CH; s++) {
                result[s / CH][(size_t) (s % CH) * Lp + i + k] += res[(size_t) s * C + k] * w;
            }
        }
        done++;
        ace_progress("separate", done, total, label);
    }
    fprintf(stderr, "[BSR] %s: %d chunks, %.1fs of audio\n", c.name.c_str(), total, (double) L / c.sample_rate);

    // stems are handed over one by one so the long buffers never exist twice
    int off = padded ? border : 0;
    out.assign(NS, {});
    for (int s = 0; s < NS; s++) {
        out[s].resize((size_t) CH * L);
        for (int ch = 0; ch < CH; ch++) {
            const float * src = result[s].data() + (size_t) ch * Lp + off;
            float *       dst = out[s].data() + (size_t) ch * L;
            for (int k = 0; k < L; k++) {
                float cnt = counter[off + k];
                dst[k]    = cnt > 0.0f ? src[k] / cnt : 0.0f;
            }
        }
        std::vector<float>().swap(result[s]);
    }
    std::vector<std::vector<float>>().swap(m->raw);
    std::vector<std::vector<float>>().swap(m->masked);
    return true;
}

// same as bsr_separate_stems with one flat [stem][ch][L] buffer
static bool bsr_separate(BSRModel * m, const float * mix, int L, int overlap, float * out,
                         bool (*cancel)(void *) = nullptr, void * cancel_data = nullptr, const char * label = "") {
    std::vector<std::vector<float>> stems;
    if (!bsr_separate_stems(m, mix, L, overlap, stems, cancel, cancel_data, label)) {
        return false;
    }
    for (size_t s = 0; s < stems.size(); s++) {
        memcpy(out + s * stems[s].size(), stems[s].data(), stems[s].size() * sizeof(float));
    }
    return true;
}
