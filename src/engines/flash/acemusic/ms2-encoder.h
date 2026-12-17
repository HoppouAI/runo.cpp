#pragma once
// ms2-encoder.h: 48 khz stereo pcm to flash latents [frames, 128], mcnameface's MS2 latent encoder (trunk plus bass patch)

#include "audio-decoder.h"
#include "backend.h"
#include "gguf-weights.h"
#include "istft.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <string>
#include <thread>
#include <vector>

struct Ms2Down {
    struct ggml_tensor *down_w, *down_b, *n1_w, *n1_b, *c1_w, *c1_b, *n2_w, *n2_b, *c2_w, *c2_b;
    int                 ft, ff;
};

struct Ms2Time {
    struct ggml_tensor *pre_w, *pre_b, *exp_w, *exp_b, *conv_w, *conv_b, *out_w, *out_b;
    int                 dilation;
};

struct Ms2Graph {
    ggml_backend_sched_t  sched = NULL;
    struct ggml_context * ctx   = NULL;
    std::vector<uint8_t>  memory;
    struct ggml_cgraph *  graph = NULL;
    int                   frames = 0;
};

struct Ms2Encoder {
    Ms2Down              down[4];
    struct ggml_tensor * proj_nw, *proj_nb, *proj_w, *proj_b, *low_w, *low_b, *wide_nw, *wide_nb, *wide_w, *wide_b;
    struct ggml_tensor * head_nw, *head_nb, *head_w, *head_b;
    struct ggml_tensor * patch_w[3], *patch_b[3];
    std::vector<Ms2Time> seq;
    std::vector<float>   mean, stdev, subspace;
    int                  dim = 640, latent = 128, sub = 16;

    BackendPair backends;
    WeightCtx   weights;
    Ms2Graph    trunk, patch;
    struct ggml_tensor *in_h = NULL, *in_low = NULL, *in_wide = NULL, *out_z = NULL, *in_feat = NULL, *out_d = NULL;
    ISTFT               fft4096, fft16384, fft2048;
    bool                loaded = false;
};

static const int MS2_FRAME = 1920, MS2_WINDOW = 96, MS2_CONTEXT = 16;

static bool ms2_encoder_load(Ms2Encoder * m, const char * path) {
    GGUFModel gf = {};
    if (!gf_load(&gf, path)) {
        return false;
    }
    m->latent        = (int) gf_get_u32(gf, "ms2.latent_dim");
    m->dim           = (int) gf_get_u32(gf, "ms2.dim");
    m->sub           = (int) gf_get_u32(gf, "ms2.subspace");
    const int layers = (int) gf_get_u32(gf, "ms2.seq_layers");
    m->backends      = backend_init("Ms2Encoder");
    wctx_init(&m->weights, 512);
    WeightCtx * w    = &m->weights;
    auto        load = [&](const std::string & name) {
        return gf_load_tensor(w, gf, name);
    };
    auto row = [&](const char * name, std::vector<float> & out) {
        struct ggml_tensor * t = ggml_get_tensor(gf.meta, name);
        const float *        p = (const float *) gf_get_data(gf, name);
        out.assign(p, p + ggml_nelements(t));
    };
    static const int strides[4][2] = { { 1, 4 }, { 1, 4 }, { 2, 2 }, { 2, 2 } };
    for (int i = 0; i < 4; i++) {
        const std::string p = std::string(i < 2 ? "joint." : "fuse.") + std::to_string(i % 2) + ".";
        Ms2Down &         d = m->down[i];
        d.down_w            = load(p + "down.weight");
        d.down_b            = load(p + "down.bias");
        d.n1_w              = load(p + "norm1.weight");
        d.n1_b              = load(p + "norm1.bias");
        d.c1_w              = load(p + "conv1.weight");
        d.c1_b              = load(p + "conv1.bias");
        d.n2_w              = load(p + "norm2.weight");
        d.n2_b              = load(p + "norm2.bias");
        d.c2_w              = load(p + "conv2.weight");
        d.c2_b              = load(p + "conv2.bias");
        d.ft                = strides[i][0];
        d.ff                = strides[i][1];
    }
    m->proj_nw = load("proj.norm.weight");
    m->proj_nb = load("proj.norm.bias");
    m->proj_w  = load("proj.linear.weight");
    m->proj_b  = load("proj.linear.bias");
    m->low_w   = load("low.weight");
    m->low_b   = load("low.bias");
    m->wide_nw = load("wide.norm.weight");
    m->wide_nb = load("wide.norm.bias");
    m->wide_w  = load("wide.linear.weight");
    m->wide_b  = load("wide.linear.bias");
    static const int dilations[6] = { 1, 2, 4, 1, 2, 4 };
    for (const char * stack : { "seq.", "seq2." }) {
        for (int i = 0; i < layers; i++) {
            const std::string p = stack + std::to_string(i) + ".";
            Ms2Time           t;
            t.pre_w    = load(p + "pre.weight");
            t.pre_b    = load(p + "pre.bias");
            t.exp_w    = load(p + "expand.weight");
            t.exp_b    = load(p + "expand.bias");
            t.conv_w   = load(p + "conv.weight");
            t.conv_b   = load(p + "conv.bias");
            t.out_w    = load(p + "out.weight");
            t.out_b    = load(p + "out.bias");
            t.dilation = dilations[i % 6];
            m->seq.push_back(t);
        }
    }
    m->head_nw = load("head.norm.weight");
    m->head_nb = load("head.norm.bias");
    m->head_w  = load("head.linear.weight");
    m->head_b  = load("head.linear.bias");
    for (int i = 0; i < 3; i++) {
        m->patch_w[i] = load("patch." + std::to_string(i) + ".weight");
        m->patch_b[i] = load("patch." + std::to_string(i) + ".bias");
    }
    row("mean", m->mean);
    row("std", m->stdev);
    row("subspace", m->subspace);
    if (!wctx_alloc(&m->weights, m->backends.backend)) {
        gf_close(&gf);
        return false;
    }
    gf_close(&gf);
    m->trunk.sched = backend_sched_new(m->backends, 4096);
    m->patch.sched = backend_sched_new(m->backends, 1024);
    m->fft4096     = istft_new(4096, 480);
    m->fft16384    = istft_new(16384, 1920);
    m->fft2048     = istft_new(2048, 120);
    m->loaded      = true;
    return true;
}

static struct ggml_tensor * ms2_affine(struct ggml_context * ctx, struct ggml_tensor * x, struct ggml_tensor * w, struct ggml_tensor * b) {
    return ggml_add(ctx, ggml_mul(ctx, x, w), b);
}

static struct ggml_tensor * ms2_layer_norm(struct ggml_context * ctx, struct ggml_tensor * x, struct ggml_tensor * w, struct ggml_tensor * b) {
    return ms2_affine(ctx, ggml_norm(ctx, x, 1e-5f), w, b);
}

static struct ggml_tensor * ms2_linear(struct ggml_context * ctx, struct ggml_tensor * w, struct ggml_tensor * b, struct ggml_tensor * x) {
    return ggml_add(ctx, ggml_mul_mat(ctx, w, x), b);
}

// x is [frequency, time, channels]
static struct ggml_tensor * ms2_conv(struct ggml_context * ctx, struct ggml_tensor * w, struct ggml_tensor * b, struct ggml_tensor * x, int sf, int st, int pad) {
    struct ggml_tensor * y = ggml_conv_2d_direct(ctx, w, ggml_reshape_4d(ctx, x, x->ne[0], x->ne[1], x->ne[2], 1), sf, st, pad, pad, 1, 1);
    y                      = ggml_reshape_3d(ctx, y, y->ne[0], y->ne[1], y->ne[2]);
    return ggml_add(ctx, y, ggml_reshape_3d(ctx, b, 1, 1, b->ne[0]));
}

static struct ggml_tensor * ms2_group_norm(struct ggml_context * ctx, struct ggml_tensor * x, struct ggml_tensor * w, struct ggml_tensor * b) {
    struct ggml_tensor * y = ggml_group_norm(ctx, x, 8, 1e-5f);
    return ggml_add(ctx, ggml_mul(ctx, y, ggml_reshape_3d(ctx, w, 1, 1, w->ne[0])), ggml_reshape_3d(ctx, b, 1, 1, b->ne[0]));
}

static struct ggml_tensor * ms2_down(struct ggml_context * ctx, const Ms2Down & d, struct ggml_tensor * x) {
    x                      = ms2_conv(ctx, d.down_w, d.down_b, x, d.ff, d.ft, 1);
    struct ggml_tensor * h = ggml_silu(ctx, ms2_group_norm(ctx, x, d.n1_w, d.n1_b));
    h                      = ms2_conv(ctx, d.c1_w, d.c1_b, h, 1, 1, 1);
    h                      = ggml_silu(ctx, ms2_group_norm(ctx, h, d.n2_w, d.n2_b));
    h                      = ms2_conv(ctx, d.c2_w, d.c2_b, h, 1, 1, 0);
    return ggml_add(ctx, x, h);
}

// gated block over [dim, frames]: depthwise dilated 5 tap conv on one half, the other half gates it
static struct ggml_tensor * ms2_time(struct ggml_context * ctx, const Ms2Time & s, struct ggml_tensor * x) {
    const int64_t        t = x->ne[1];
    struct ggml_tensor * e = ms2_linear(ctx, s.exp_w, s.exp_b, ms2_layer_norm(ctx, x, s.pre_w, s.pre_b));
    const int64_t        c = e->ne[0] / 2;
    struct ggml_tensor * a = ggml_cont(ctx, ggml_view_2d(ctx, e, c, t, e->nb[1], 0));
    struct ggml_tensor * g = ggml_view_2d(ctx, e, c, t, e->nb[1], c * sizeof(float));
    const int            d = s.dilation;
    struct ggml_tensor * p = ggml_pad_ext(ctx, a, 0, 0, 2 * d, 2 * d, 0, 0, 0, 0);
    struct ggml_tensor * acc = nullptr;
    for (int k = 0; k < 5; k++) {
        struct ggml_tensor * tap  = ggml_view_2d(ctx, p, c, t, p->nb[1], (size_t) k * d * p->nb[1]);
        struct ggml_tensor * term = ggml_mul(ctx, tap, ggml_view_1d(ctx, s.conv_w, c, (size_t) k * c * sizeof(float)));
        acc                       = acc ? ggml_add(ctx, acc, term) : term;
    }
    struct ggml_tensor * h = ggml_mul(ctx, ggml_silu(ctx, ggml_add(ctx, acc, s.conv_b)), g);
    return ggml_add(ctx, x, ms2_linear(ctx, s.out_w, s.out_b, h));
}

static void ms2_graph_reset(Ms2Graph & g, size_t nodes) {
    if (g.ctx) {
        ggml_backend_sched_reset(g.sched);
        ggml_free(g.ctx);
    }
    g.memory.resize(ggml_tensor_overhead() * nodes + ggml_graph_overhead_custom(nodes, false));
    struct ggml_init_params params = { g.memory.size(), g.memory.data(), true };
    g.ctx                          = ggml_init(params);
}

static void ms2_graph_finish(Ms2Graph & g, struct ggml_tensor * out, size_t nodes, int frames, const char * what) {
    g.graph = ggml_new_graph_custom(g.ctx, nodes, false);
    ggml_build_forward_expand(g.graph, out);
    if (!ggml_backend_sched_alloc_graph(g.sched, g.graph)) {
        fprintf(stderr, "[Ms2Encoder] FATAL: %s graph allocation failed for %d frames\n", what, frames);
        runo::fatal();
    }
    g.frames = frames;
}

static void ms2_trunk_build(Ms2Encoder * m, int frames) {
    ms2_graph_reset(m->trunk, 4096);
    struct ggml_context * ctx = m->trunk.ctx;
    m->in_h                   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 512, 4 * frames, 48);
    m->in_low                 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 512, frames);
    m->in_wide                = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8192, frames);
    ggml_set_input(m->in_h);
    ggml_set_input(m->in_low);
    ggml_set_input(m->in_wide);
    struct ggml_tensor * h = m->in_h;
    for (const Ms2Down & d : m->down) {
        h = ms2_down(ctx, d, h);
    }
    // [8, frames, 256] to [256 * 8, frames], channel slowest like the reference's reshape
    h = ggml_reshape_2d(ctx, ggml_cont(ctx, ggml_permute(ctx, h, 0, 2, 1, 3)), h->ne[0] * h->ne[2], h->ne[1]);
    h = ms2_linear(ctx, m->proj_w, m->proj_b, ms2_layer_norm(ctx, h, m->proj_nw, m->proj_nb));
    h = ggml_add(ctx, h, ms2_linear(ctx, m->low_w, m->low_b, m->in_low));
    h = ggml_add(ctx, h, ms2_linear(ctx, m->wide_w, m->wide_b, ms2_layer_norm(ctx, m->in_wide, m->wide_nw, m->wide_nb)));
    for (const Ms2Time & s : m->seq) {
        h = ms2_time(ctx, s, h);
    }
    m->out_z = ms2_linear(ctx, m->head_w, m->head_b, ms2_layer_norm(ctx, h, m->head_nw, m->head_nb));
    ggml_set_output(m->out_z);
    ms2_graph_finish(m->trunk, m->out_z, 4096, frames, "trunk");
}

// a k = 3 conv along time as one matmul over the input shifted by -1, 0 and +1 frames
static struct ggml_tensor * ms2_conv1d3(struct ggml_context * ctx, struct ggml_tensor * w, struct ggml_tensor * b, struct ggml_tensor * x) {
    const int64_t        c = x->ne[0], t = x->ne[1];
    struct ggml_tensor * p = ggml_pad_ext(ctx, x, 0, 0, 1, 1, 0, 0, 0, 0);
    struct ggml_tensor * s = nullptr;
    for (int k = 0; k < 3; k++) {
        struct ggml_tensor * v = ggml_cont(ctx, ggml_view_2d(ctx, p, c, t, p->nb[1], (size_t) k * p->nb[1]));
        s                      = s ? ggml_concat(ctx, s, v, 0) : v;
    }
    return ms2_linear(ctx, w, b, s);
}

static void ms2_patch_build(Ms2Encoder * m, int frames) {
    ms2_graph_reset(m->patch, 256);
    struct ggml_context * ctx = m->patch.ctx;
    m->in_feat                = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 960, frames);
    ggml_set_input(m->in_feat);
    struct ggml_tensor * h = ggml_silu(ctx, ms2_conv1d3(ctx, m->patch_w[0], m->patch_b[0], m->in_feat));
    h                      = ggml_silu(ctx, ms2_conv1d3(ctx, m->patch_w[1], m->patch_b[1], h));
    m->out_d               = ms2_linear(ctx, m->patch_w[2], m->patch_b[2], h);
    ggml_set_output(m->out_d);
    ms2_graph_finish(m->patch, m->out_d, 256, frames, "patch");
}

typedef std::complex<float> ms2c;

// torch.stft(center=True, pad_mode='constant') of mono audio, first `bins` bins of `steps` frames, two frames per complex fft
static std::vector<ms2c> ms2_stft(const ISTFT & f, const float * x, int64_t samples, int steps, int bins) {
    const int         n = f.fft_size;
    std::vector<ms2c> out((size_t) steps * bins);
    const int         pairs   = (steps + 1) / 2;
    const int         workers = std::max(1, std::min(8, (int) std::thread::hardware_concurrency()));
    auto              frame   = [&](int j, int i) {
        const int64_t s = (int64_t) j * f.hop - n / 2 + i;
        return j < steps && s >= 0 && s < samples ? (double) x[s] * f.window[i] : 0.0;
    };
    auto work = [&](int first) {
        std::vector<std::complex<double>> buf(n);
        for (int p = first; p < pairs; p += workers) {
            const int a = 2 * p, b = 2 * p + 1;
            for (int i = 0; i < n; i++) {
                buf[i] = std::complex<double>(frame(a, i), frame(b, i));
            }
            istft_inverse_fft(f, buf);
            // the inverse transform of real input is the conjugate of the forward one
            for (int k = 0; k < bins; k++) {
                const std::complex<double> zk = std::conj(buf[k]), zn = std::conj(buf[(n - k) % n]);
                const std::complex<double> xa = (zk + std::conj(zn)) * 0.5;
                const std::complex<double> xb = (zk - std::conj(zn)) * std::complex<double>(0.0, 0.5);
                out[(size_t) a * bins + k]    = ms2c((float) xa.real(), (float) xa.imag());
                if (b < steps) out[(size_t) b * bins + k] = ms2c((float) xb.real(), (float) xb.imag());
            }
        }
    };
    std::vector<std::thread> pool;
    for (int w = 1; w < workers; w++) {
        pool.emplace_back(work, w);
    }
    work(0);
    for (std::thread & t : pool) {
        t.join();
    }
    return out;
}

static inline ms2c ms2_comp(ms2c v, float eps, float power) {
    return v / std::pow(std::abs(v) + eps, power);
}

// one window of interleaved stereo, frames * 1920 samples, to [frames, latent]
static std::vector<float> ms2_encoder_window(Ms2Encoder * m, AudioDecoder * decoder, const float * pcm, int frames) {
    const int64_t      samples = (int64_t) frames * MS2_FRAME;
    const int          steps   = 4 * frames;
    std::vector<float> mid(samples), side(samples);
    for (int64_t i = 0; i < samples; i++) {
        mid[i]  = (pcm[i * 2] + pcm[i * 2 + 1]) * 0.5f;
        side[i] = (pcm[i * 2] - pcm[i * 2 + 1]) * 0.5f;
    }
    const std::vector<ms2c> sm = ms2_stft(m->fft4096, mid.data(), samples, steps, 2048);
    const std::vector<ms2c> ss = ms2_stft(m->fft4096, side.data(), samples, steps, 2048);

    // trunk inputs
    std::vector<float> h((size_t) 48 * steps * 512), low((size_t) 512 * frames), wide((size_t) 8192 * frames);
    const int          workers = std::max(1, std::min(8, (int) std::thread::hardware_concurrency()));
    auto               rows    = [&](int first) {
    for (int t = first; t < steps; t += workers) {
        for (int k = 0; k < 2048; k++) {
            const ms2c   xm = sm[(size_t) t * 2048 + k], xs = ss[(size_t) t * 2048 + k];
            const float  mm = std::abs(xm), ms = std::abs(xs);
            const ms2c   um = xm / (mm + 1e-4f), us = xs / (ms + 1e-4f);
            const ms2c   pm = t > 0 ? sm[(size_t) (t - 1) * 2048 + k] : ms2c(0), ps = t > 0 ? ss[(size_t) (t - 1) * 2048 + k] : ms2c(0);
            const ms2c   rm = t > 0 ? um * std::conj(pm / (std::abs(pm) + 1e-4f)) : ms2c(0);
            const ms2c   rs = t > 0 ? us * std::conj(ps / (std::abs(ps) + 1e-4f)) : ms2c(0);
            const ms2c   cm = ms2_comp(xm, 1e-4f, 0.7f), cs = ms2_comp(xs, 1e-4f, 0.7f), cross = us * std::conj(um);
            const float  feat[12] = { cm.real(), cm.imag(), rm.real(), rm.imag(), cs.real(), cs.imag(), rs.real(), rs.imag(), cross.real(), cross.imag(),
                                      std::log((ms + 1e-4f) / (mm + 1e-4f)) / 4.0f, ms / (mm + ms + 1e-4f) };
            const int    f = k / 4, base = (k % 4) * 12;
            for (int i = 0; i < 12; i++) {
                h[((size_t) (base + i) * steps + t) * 512 + f] = feat[i];
            }
            const int frame = t / 4, hop = t % 4;
            if (k < 64) {
                low[(size_t) frame * 512 + hop * 128 + k * 2]     = cm.real();
                low[(size_t) frame * 512 + hop * 128 + k * 2 + 1] = cm.imag();
            }
            if (k % 2 == 0) {
                const ms2c ym = sm[(size_t) t * 2048 + k + 1], ys = ss[(size_t) t * 2048 + k + 1];
                const float wm = 0.5f * (std::pow(mm + 1e-4f, 0.3f) + std::pow(std::abs(ym) + 1e-4f, 0.3f));
                const float ws = 0.5f * (std::pow(ms + 1e-4f, 0.3f) + std::pow(std::abs(ys) + 1e-4f, 0.3f));
                wide[(size_t) frame * 8192 + hop * 1024 + k / 2]        = wm;
                wide[(size_t) frame * 8192 + 4096 + hop * 1024 + k / 2] = ws;
            }
        }
    }
    };
    {
        std::vector<std::thread> pool;
        for (int w = 1; w < workers; w++) {
            pool.emplace_back(rows, w);
        }
        rows(0);
        for (std::thread & t : pool) {
            t.join();
        }
    }
    if (m->trunk.frames != frames) {
        ms2_trunk_build(m, frames);
    }
    ggml_backend_tensor_set(m->in_h, h.data(), 0, h.size() * sizeof(float));
    ggml_backend_tensor_set(m->in_low, low.data(), 0, low.size() * sizeof(float));
    ggml_backend_tensor_set(m->in_wide, wide.data(), 0, wide.size() * sizeof(float));
    ggml_backend_sched_graph_compute(m->trunk.sched, m->trunk.graph);
    const int          L = m->latent;
    std::vector<float> z((size_t) frames * L);
    ggml_backend_tensor_get(m->out_z, z.data(), 0, z.size() * sizeof(float));
    for (int t = 0; t < frames; t++) {
        for (int c = 0; c < L; c++) {
            z[(size_t) t * L + c] = m->mean[c] + m->stdev[c] * z[(size_t) t * L + c];
        }
    }

    // the decoder's low mid for the trunk latent, back to audio and through the same stft as the input
    const std::vector<float> lowspec = audio_decoder_low(decoder, z.data(), frames);
    const int                istft_frames = steps + 1;
    std::vector<float>       spec((size_t) 2 * 2048 * istft_frames, 0.0f), lowmid(samples);
    for (int part = 0; part < 2; part++) {
        for (int t = 0; t < steps; t++) {
            for (int k = 0; k < 32; k++) {
                const float l = lowspec[(((size_t) 0 * 2 + part) * steps + t) * 32 + k], r = lowspec[(((size_t) 1 * 2 + part) * steps + t) * 32 + k];
                spec[((size_t) part * istft_frames + t) * 2048 + k] = (l + r) * 0.5f;
            }
        }
    }
    istft_run(m->fft4096, spec.data(), istft_frames, (int) samples, lowmid.data(), 1);
    const std::vector<ms2c> sp = ms2_stft(m->fft4096, lowmid.data(), samples, steps, 16);
    const std::vector<ms2c> sa = ms2_stft(m->fft16384, mid.data(), samples, frames, 32);
    const std::vector<ms2c> sf = ms2_stft(m->fft2048, mid.data(), samples, 16 * frames, 7);

    std::vector<float> feat((size_t) 960 * frames);
    for (int t = 0; t < frames; t++) {
        float * o = feat.data() + (size_t) t * 960;
        for (int c = 0; c < L; c++) {
            o[c] = (z[(size_t) t * L + c] - m->mean[c]) / m->stdev[c];
        }
        for (int hop = 0; hop < 4; hop++) {
            for (int k = 0; k < 16; k++) {
                const ms2c s = sm[(size_t) (4 * t + hop) * 2048 + k], p = sp[(size_t) (4 * t + hop) * 16 + k];
                const ms2c c = ms2_comp(s, 1e-4f, 0.7f);
                const ms2c d = 2.0f * (s - p) / std::pow(1.0f + std::abs(s) + std::abs(p), 0.65f);
                o[128 + hop * 32 + k * 2]     = c.real();
                o[128 + hop * 32 + k * 2 + 1] = c.imag();
                o[832 + hop * 32 + k * 2]     = d.real();
                o[832 + hop * 32 + k * 2 + 1] = d.imag();
            }
        }
        for (int k = 0; k < 32; k++) {
            const ms2c a = sa[(size_t) t * 32 + k], c = ms2_comp(a, 1e-4f, 0.7f);
            ms2c       r = 0;
            if (t > 0) {
                const ms2c prev = sa[(size_t) (t - 1) * 32 + k];
                r               = 3.0f * (a / (std::abs(a) + 2.0f)) * std::conj(prev / (std::abs(prev) + 2.0f));
            }
            o[256 + k * 2]          = c.real();
            o[256 + k * 2 + 1]      = c.imag();
            o[256 + 64 + k * 2]     = r.real();
            o[256 + 64 + k * 2 + 1] = r.imag();
        }
        for (int hop = 0; hop < 16; hop++) {
            const int j = 16 * t + hop;
            for (int k = 0; k < 7; k++) {
                const ms2c f = sf[(size_t) j * 7 + k], c = ms2_comp(f, 1e-4f, 0.7f);
                ms2c       r = 0;
                if (j > 0) {
                    const ms2c prev = sf[(size_t) (j - 1) * 7 + k];
                    r               = (f / (std::abs(f) + 1e-3f)) * std::conj(prev / (std::abs(prev) + 1e-3f));
                }
                o[384 + hop * 28 + k * 2]          = c.real();
                o[384 + hop * 28 + k * 2 + 1]      = c.imag();
                o[384 + hop * 28 + 14 + k * 2]     = r.real();
                o[384 + hop * 28 + 14 + k * 2 + 1] = r.imag();
            }
        }
    }
    if (m->patch.frames != frames) {
        ms2_patch_build(m, frames);
    }
    ggml_backend_tensor_set(m->in_feat, feat.data(), 0, feat.size() * sizeof(float));
    ggml_backend_sched_graph_compute(m->patch.sched, m->patch.graph);
    std::vector<float> d((size_t) frames * L);
    ggml_backend_tensor_get(m->out_d, d.data(), 0, d.size() * sizeof(float));
    // the correction only moves the latent inside the bass subspace
    const int          S = m->sub;
    std::vector<float> c(S);
    for (int t = 0; t < frames; t++) {
        std::fill(c.begin(), c.end(), 0.0f);
        for (int i = 0; i < L; i++) {
            const float v = d[(size_t) t * L + i] * m->stdev[i];
            for (int j = 0; j < S; j++) c[j] += v * m->subspace[(size_t) i * S + j];
        }
        for (int i = 0; i < L; i++) {
            float add = 0.0f;
            for (int j = 0; j < S; j++) add += c[j] * m->subspace[(size_t) i * S + j];
            z[(size_t) t * L + i] += add;
        }
    }
    return z;
}

// interleaved stereo 48 khz to [frames, latent], 96 frame windows with 16 frames of context each side
static std::vector<float> ms2_encoder_run(Ms2Encoder * m, AudioDecoder * decoder, std::vector<float> pcm) {
    const int64_t samples = (int64_t) pcm.size() / 2;
    const int     total   = (int) std::max<int64_t>(1, (samples + MS2_FRAME - 1) / MS2_FRAME);
    pcm.resize((size_t) total * MS2_FRAME * 2, 0.0f);
    const int          L = m->latent;
    std::vector<float> out((size_t) total * L);
    for (int s = 0; s < total; s += MS2_WINDOW) {
        const int          a = std::max(0, s - MS2_CONTEXT), e = std::min(total, s + MS2_WINDOW + MS2_CONTEXT);
        std::vector<float> z = ms2_encoder_window(m, decoder, pcm.data() + (size_t) a * MS2_FRAME * 2, e - a);
        const int          n = std::min(MS2_WINDOW, total - s);
        std::copy(z.begin() + (size_t) (s - a) * L, z.begin() + (size_t) (s - a + n) * L, out.begin() + (size_t) s * L);
    }
    return out;
}

static void ms2_encoder_free(Ms2Encoder * m) {
    if (!m->loaded) {
        return;
    }
    for (Ms2Graph * g : { &m->trunk, &m->patch }) {
        if (g->ctx) ggml_free(g->ctx);
        ggml_backend_sched_free(g->sched);
    }
    wctx_free(&m->weights);
    backend_release(m->backends.backend, m->backends.cpu_backend);
    m->loaded = false;
}
