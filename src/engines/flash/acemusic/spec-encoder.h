#pragma once
// spec-encoder.h: 48 khz stereo pcm to flash latents [frames, 128], the one pass part of romananderson's AceSpecEncoderV2

#include "backend.h"
#include "gguf-weights.h"

#include <algorithm>
#include <cmath>
#include <deque>
#include <string>
#include <vector>

struct SpecDownBlock {
    struct ggml_tensor *a1, *ib1, *a2, *ib2, *conv1_w, *conv1_b, *conv2_w, *conv2_b;
    struct ggml_tensor *proj_w = nullptr, *proj_b = nullptr;
    int                 st_t = 1, st_f = 1, pad_f0 = 0, pad_f1 = 0, pad_t0 = 0, pad_t1 = 0;
};

struct SpecSeqBlock {
    struct ggml_tensor *dw_norm, *dw_w, *dw_b, *pw1_w, *pw1_b, *pw2_w, *pw2_b, *gamma_conv;
    struct ggml_tensor *attn_norm, *qkv, *o_proj, *gamma_attn;
    struct ggml_tensor *ffn_norm, *w12, *w3, *gamma_ffn;
};

struct SpecEncoder {
    struct ggml_tensor *       basis_a, *basis_b, *in_a_w, *in_a_b, *in_b_w, *in_b_b;
    struct ggml_tensor *       proj_a_w, *proj_a_b, *proj_b_w, *proj_b_b, *z_norm, *z_w, *z_b;
    std::vector<SpecDownBlock> stream_a, stream_b;
    SpecDownBlock              post_a;
    std::vector<SpecSeqBlock>  seq;
    int                        dim = 768, heads = 12, latent = 128;

    BackendPair          backends;
    ggml_backend_sched_t sched = NULL;
    WeightCtx            weights;

    struct ggml_context * graph_ctx = NULL;
    std::vector<uint8_t>  graph_memory;
    struct ggml_cgraph *  graph = NULL;
    struct ggml_tensor *  frames_a = NULL, *frames_b = NULL, *positions = NULL, *output = NULL;
    int                   graph_frames = 0;
    bool                  loaded       = false;
};

static const int SPEC_HOP = 480, SPEC_SAMPLES_PER_FRAME = 1920, SPEC_WINDOW = 128, SPEC_STRIDE = 96;
static const int SPEC_STRIDES_A[7][2] = { { 1, 2 }, { 1, 2 }, { 1, 4 }, { 1, 2 }, { 1, 2 }, { 2, 2 }, { 2, 2 } };
static const int SPEC_STRIDES_B[7][2] = { { 1, 2 }, { 1, 2 }, { 1, 3 }, { 1, 2 }, { 1, 2 }, { 2, 2 }, { 2, 1 } };

static SpecDownBlock spec_load_block(WeightCtx * w, const GGUFModel & gf, const std::string & p, int st_t, int st_f) {
    SpecDownBlock b;
    b.a1      = gf_load_tensor(w, gf, p + ".act1.a");
    b.ib1     = gf_load_tensor(w, gf, p + ".act1.ib");
    b.a2      = gf_load_tensor(w, gf, p + ".act2.a");
    b.ib2     = gf_load_tensor(w, gf, p + ".act2.ib");
    b.conv1_w = gf_load_tensor(w, gf, p + ".conv1.weight");
    b.conv1_b = gf_load_tensor(w, gf, p + ".conv1.bias");
    b.conv2_w = gf_load_tensor(w, gf, p + ".conv2.weight");
    b.conv2_b = gf_load_tensor(w, gf, p + ".conv2.bias");
    b.proj_w  = gf_try_load_tensor(w, gf, p + ".proj.weight");
    b.proj_b  = b.proj_w ? gf_load_tensor(w, gf, p + ".proj.bias") : nullptr;
    b.st_t    = st_t;
    b.st_f    = st_f;
    // same split as the reference: kernel minus stride, the odd one extra on the far side
    const int kt = std::max(3, 2 * st_t), kf = std::max(3, 2 * st_f);
    b.pad_t0     = (kt - st_t) / 2;
    b.pad_t1     = kt - st_t - b.pad_t0;
    b.pad_f0     = (kf - st_f) / 2;
    b.pad_f1     = kf - st_f - b.pad_f0;
    return b;
}

static bool spec_encoder_load(SpecEncoder * m, const char * path) {
    GGUFModel gf = {};
    if (!gf_load(&gf, path)) {
        return false;
    }
    m->latent        = (int) gf_get_u32(gf, "encoder.latent_dim");
    m->dim           = (int) gf_get_u32(gf, "encoder.seq_dim");
    m->heads         = (int) gf_get_u32(gf, "encoder.seq_heads");
    const int layers = (int) gf_get_u32(gf, "encoder.seq_layers");
    if ((int) gf_get_u32(gf, "encoder.stream_a") != 7 || (int) gf_get_u32(gf, "encoder.stream_b") != 7) {
        fprintf(stderr, "[SpecEncoder] unexpected stream depth in %s\n", path);
        gf_close(&gf);
        return false;
    }
    m->backends = backend_init("SpecEncoder");
    m->sched    = backend_sched_new(m->backends, 8192);
    wctx_init(&m->weights, 512);
    WeightCtx * w    = &m->weights;
    auto        load = [&](const std::string & name) {
        return gf_load_tensor(w, gf, name);
    };
    m->basis_a = load("stft.4096");
    m->basis_b = load("stft.960");
    m->in_a_w  = load("in_a.weight");
    m->in_a_b  = load("in_a.bias");
    m->in_b_w  = load("in_b.weight");
    m->in_b_b  = load("in_b.bias");
    for (int i = 0; i < 7; i++) {
        m->stream_a.push_back(spec_load_block(w, gf, "stream_a." + std::to_string(i), SPEC_STRIDES_A[i][0], SPEC_STRIDES_A[i][1]));
        m->stream_b.push_back(spec_load_block(w, gf, "stream_b." + std::to_string(i), SPEC_STRIDES_B[i][0], SPEC_STRIDES_B[i][1]));
    }
    m->post_a   = spec_load_block(w, gf, "post_a", 1, 1);
    m->proj_a_w = load("proj_a.weight");
    m->proj_a_b = load("proj_a.bias");
    m->proj_b_w = load("proj_b.weight");
    m->proj_b_b = load("proj_b.bias");
    for (int i = 0; i < layers; i++) {
        const std::string p = "seq." + std::to_string(i) + ".";
        SpecSeqBlock      s;
        s.dw_norm    = load(p + "dw_norm");
        s.dw_w       = load(p + "dw.weight");
        s.dw_b       = load(p + "dw.bias");
        s.pw1_w      = load(p + "dw_pw1.weight");
        s.pw1_b      = load(p + "dw_pw1.bias");
        s.pw2_w      = load(p + "dw_pw2.weight");
        s.pw2_b      = load(p + "dw_pw2.bias");
        s.gamma_conv = load(p + "gamma_conv");
        s.attn_norm  = load(p + "attn_norm");
        s.qkv        = load(p + "qkv.weight");
        s.o_proj     = load(p + "o_proj.weight");
        s.gamma_attn = load(p + "gamma_attn");
        s.ffn_norm   = load(p + "ffn_norm");
        s.w12        = load(p + "w12.weight");
        s.w3         = load(p + "w3.weight");
        s.gamma_ffn  = load(p + "gamma_ffn");
        m->seq.push_back(s);
    }
    m->z_norm = load("z0_norm");
    m->z_w    = load("z0_head.weight");
    m->z_b    = load("z0_head.bias");
    if (!wctx_alloc(&m->weights, m->backends.backend)) {
        gf_close(&gf);
        return false;
    }
    gf_close(&gf);
    m->loaded = true;
    return true;
}

// x is [frequency, time, channels] as everywhere in the decoder
static struct ggml_tensor * spec_conv(struct ggml_context * ctx,
                                      struct ggml_tensor *  w,
                                      struct ggml_tensor *  b,
                                      struct ggml_tensor *  x,
                                      int                   st_f,
                                      int                   st_t,
                                      int                   pad_f,
                                      int                   pad_t) {
    struct ggml_tensor * y = ggml_conv_2d_direct(ctx, w, ggml_reshape_4d(ctx, x, x->ne[0], x->ne[1], x->ne[2], 1), st_f, st_t, pad_f, pad_t, 1, 1);
    y                      = ggml_reshape_3d(ctx, y, y->ne[0], y->ne[1], y->ne[2]);
    return ggml_add(ctx, y, ggml_reshape_3d(ctx, b, 1, 1, b->ne[0]));
}

static struct ggml_tensor * spec_snake(struct ggml_context * ctx, struct ggml_tensor * x, struct ggml_tensor * a, struct ggml_tensor * ib) {
    struct ggml_tensor * wave = ggml_sin(ctx, ggml_mul(ctx, x, a));
    return ggml_add(ctx, x, ggml_mul(ctx, ggml_sqr(ctx, wave), ib));
}

static struct ggml_tensor * spec_block(struct ggml_context * ctx, const SpecDownBlock & b, struct ggml_tensor * x) {
    struct ggml_tensor * sc = x;
    if (b.proj_w) {
        if (b.st_f > 1 || b.st_t > 1) {
            sc = ggml_pool_2d(ctx, x, GGML_OP_POOL_AVG, b.st_f, b.st_t, b.st_f, b.st_t, 0, 0);
        }
        sc = spec_conv(ctx, b.proj_w, b.proj_b, sc, 1, 1, 0, 0);
    }
    struct ggml_tensor * h = spec_conv(ctx, b.conv1_w, b.conv1_b, spec_snake(ctx, x, b.a1, b.ib1), 1, 1, 1, 1);
    h                      = spec_snake(ctx, h, b.a2, b.ib2);
    if (b.pad_f0 == b.pad_f1 && b.pad_t0 == b.pad_t1) {
        h = spec_conv(ctx, b.conv2_w, b.conv2_b, h, b.st_f, b.st_t, b.pad_f0, b.pad_t0);
    } else {
        h = ggml_pad_ext(ctx, h, b.pad_f0, b.pad_f1, b.pad_t0, b.pad_t1, 0, 0, 0, 0);
        h = spec_conv(ctx, b.conv2_w, b.conv2_b, h, b.st_f, b.st_t, 0, 0);
    }
    return ggml_add(ctx, h, sc);
}

// spec is [2 * bins, steps, 2] (real parts then imaginary, left then right), out [bins, steps, 10]
static struct ggml_tensor * spec_planes(struct ggml_context * ctx, struct ggml_tensor * spec) {
    const int64_t bins = spec->ne[0] / 2, steps = spec->ne[1];
    auto          part = [&](int channel, int imag) {
        return ggml_cont(ctx, ggml_view_2d(ctx, spec, bins, steps, spec->nb[1], channel * spec->nb[2] + imag * bins * sizeof(float)));
    };
    struct ggml_tensor * lr = part(0, 0), *li = part(0, 1), *rr = part(1, 0), *ri = part(1, 1);
    const float          k  = 0.70710678f;
    struct ggml_tensor * mr = ggml_scale(ctx, ggml_add(ctx, lr, rr), k), *mi = ggml_scale(ctx, ggml_add(ctx, li, ri), k);
    struct ggml_tensor * sr = ggml_scale(ctx, ggml_sub(ctx, lr, rr), k), *si = ggml_scale(ctx, ggml_sub(ctx, li, ri), k);
    auto                 log_mag = [&](struct ggml_tensor * re, struct ggml_tensor * im) {
        struct ggml_tensor * p = ggml_scale_bias(ctx, ggml_add(ctx, ggml_sqr(ctx, re), ggml_sqr(ctx, im)), 1.0f, 1e-8f);
        return ggml_scale(ctx, ggml_log(ctx, ggml_scale_bias(ctx, ggml_sqrt(ctx, p), 1.0f, 1e-4f)), 0.20f);
    };
    struct ggml_tensor * planes[10] = { lr, li, rr, ri, mr, mi, sr, si, log_mag(mr, mi), log_mag(sr, si) };
    struct ggml_tensor * out        = ggml_reshape_3d(ctx, planes[0], bins, steps, 1);
    for (int i = 1; i < 10; i++) {
        out = ggml_concat(ctx, out, ggml_reshape_3d(ctx, planes[i], bins, steps, 1), 2);
    }
    return out;
}

static struct ggml_tensor * spec_rms(struct ggml_context * ctx, struct ggml_tensor * x, struct ggml_tensor * w) {
    return ggml_mul(ctx, ggml_rms_norm(ctx, x, 1e-6f), w);
}

static struct ggml_tensor * spec_linear(struct ggml_context * ctx, struct ggml_tensor * w, struct ggml_tensor * b, struct ggml_tensor * x) {
    struct ggml_tensor * y = ggml_mul_mat(ctx, w, x);
    return b ? ggml_add(ctx, y, b) : y;
}

static struct ggml_tensor * spec_seq_block(struct ggml_context * ctx, const SpecEncoder * m, const SpecSeqBlock & s, struct ggml_tensor * x, struct ggml_tensor * pos) {
    const int64_t d = x->ne[0], t = x->ne[1], hd = d / m->heads;
    // depthwise 7 tap conv as shifted views of the padded sequence
    struct ggml_tensor * hp  = ggml_pad_ext(ctx, spec_rms(ctx, x, s.dw_norm), 0, 0, 3, 3, 0, 0, 0, 0);
    struct ggml_tensor * acc = nullptr;
    for (int k = 0; k < 7; k++) {
        struct ggml_tensor * tap  = ggml_view_2d(ctx, hp, d, t, hp->nb[1], k * hp->nb[1]);
        struct ggml_tensor * term = ggml_mul(ctx, tap, ggml_view_1d(ctx, s.dw_w, d, k * d * sizeof(float)));
        acc                       = acc ? ggml_add(ctx, acc, term) : term;
    }
    struct ggml_tensor * h = ggml_add(ctx, acc, s.dw_b);
    h                      = spec_linear(ctx, s.pw2_w, s.pw2_b, ggml_silu(ctx, spec_linear(ctx, s.pw1_w, s.pw1_b, h)));
    x                      = ggml_add(ctx, x, ggml_mul(ctx, h, s.gamma_conv));

    struct ggml_tensor * qkv  = ggml_mul_mat(ctx, s.qkv, spec_rms(ctx, x, s.attn_norm));
    auto                 head = [&](int which) {
        struct ggml_tensor * v = ggml_view_3d(ctx, qkv, hd, m->heads, t, hd * sizeof(float), qkv->nb[1], which * d * sizeof(float));
        return ggml_cont(ctx, v);
    };
    struct ggml_tensor * q = ggml_rope_ext(ctx, head(0), pos, nullptr, (int) hd, GGML_ROPE_TYPE_NEOX, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    struct ggml_tensor * k = ggml_rope_ext(ctx, head(1), pos, nullptr, (int) hd, GGML_ROPE_TYPE_NEOX, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    struct ggml_tensor * v = head(2);
    q                      = ggml_cont(ctx, ggml_permute(ctx, q, 0, 2, 1, 3));  // [hd, t, heads]
    k                      = ggml_cont(ctx, ggml_permute(ctx, k, 0, 2, 1, 3));
    v                      = ggml_cont(ctx, ggml_permute(ctx, v, 1, 2, 0, 3));  // [t, hd, heads]
    struct ggml_tensor * kq = ggml_soft_max_ext(ctx, ggml_mul_mat(ctx, k, q), nullptr, 1.0f / sqrtf((float) hd), 0.0f);
    struct ggml_tensor * o  = ggml_mul_mat(ctx, v, kq);                           // [hd, t, heads]
    o                       = ggml_reshape_2d(ctx, ggml_cont(ctx, ggml_permute(ctx, o, 0, 2, 1, 3)), d, t);
    x                       = ggml_add(ctx, x, ggml_mul(ctx, ggml_mul_mat(ctx, s.o_proj, o), s.gamma_attn));

    struct ggml_tensor * g    = ggml_mul_mat(ctx, s.w12, spec_rms(ctx, x, s.ffn_norm));
    const int64_t        half = g->ne[0] / 2;
    struct ggml_tensor * g1   = ggml_cont(ctx, ggml_view_2d(ctx, g, half, t, g->nb[1], 0));
    struct ggml_tensor * g2   = ggml_cont(ctx, ggml_view_2d(ctx, g, half, t, g->nb[1], half * sizeof(float)));
    struct ggml_tensor * f    = ggml_mul_mat(ctx, s.w3, ggml_mul(ctx, ggml_silu(ctx, g1), g2));
    return ggml_add(ctx, x, ggml_mul(ctx, f, s.gamma_ffn));
}

// stream output [frequency, frames, channels] to [frequency * channels, frames], channel slowest like the reference's reshape
static struct ggml_tensor * spec_flatten(struct ggml_context * ctx, struct ggml_tensor * h) {
    struct ggml_tensor * p = ggml_cont(ctx, ggml_permute(ctx, h, 0, 2, 1, 3));
    return ggml_reshape_2d(ctx, p, h->ne[0] * h->ne[2], h->ne[1]);
}

static void spec_encoder_build(SpecEncoder * m, int frames) {
    if (m->graph_ctx) {
        ggml_backend_sched_reset(m->sched);
        ggml_free(m->graph_ctx);
    }
    m->graph_memory.resize(ggml_tensor_overhead() * 8192 + ggml_graph_overhead_custom(8192, false));
    struct ggml_init_params params = { m->graph_memory.size(), m->graph_memory.data(), true };
    struct ggml_context *   ctx    = ggml_init(params);

    const int steps = frames * SPEC_SAMPLES_PER_FRAME / SPEC_HOP;
    m->frames_a     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4096, (int64_t) steps * 2);
    m->frames_b     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 960, (int64_t) steps * 2);
    m->positions    = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, frames);
    ggml_set_input(m->frames_a);
    ggml_set_input(m->frames_b);
    ggml_set_input(m->positions);

    struct ggml_tensor * spec_a = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, m->basis_a, m->frames_a), 4096, steps, 2);
    struct ggml_tensor * spec_b = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, m->basis_b, m->frames_b), 960, steps, 2);

    struct ggml_tensor * ha = spec_conv(ctx, m->in_a_w, m->in_a_b, spec_planes(ctx, spec_a), 1, 1, 2, 2);
    for (const SpecDownBlock & b : m->stream_a) {
        ha = spec_block(ctx, b, ha);
    }
    ha                     = spec_block(ctx, m->post_a, ha);
    struct ggml_tensor * hb = spec_conv(ctx, m->in_b_w, m->in_b_b, spec_planes(ctx, spec_b), 1, 1, 2, 2);
    for (const SpecDownBlock & b : m->stream_b) {
        hb = spec_block(ctx, b, hb);
    }
    struct ggml_tensor * fa  = spec_linear(ctx, m->proj_a_w, m->proj_a_b, spec_flatten(ctx, ha));
    struct ggml_tensor * fb  = spec_linear(ctx, m->proj_b_w, m->proj_b_b, spec_flatten(ctx, hb));
    struct ggml_tensor * seq = ggml_concat(ctx, fa, fb, 0);
    for (const SpecSeqBlock & s : m->seq) {
        seq = spec_seq_block(ctx, m, s, seq, m->positions);
    }
    m->output = spec_linear(ctx, m->z_w, m->z_b, spec_rms(ctx, seq, m->z_norm));
    ggml_set_output(m->output);

    m->graph = ggml_new_graph_custom(ctx, 8192, false);
    ggml_build_forward_expand(m->graph, m->output);
    if (!ggml_backend_sched_alloc_graph(m->sched, m->graph)) {
        fprintf(stderr, "[SpecEncoder] FATAL: graph allocation failed for %d frames\n", frames);
        runo::fatal();
    }
    m->graph_ctx    = ctx;
    m->graph_frames = frames;
    fprintf(stderr, "[SpecEncoder] graph: %d nodes for %d frames\n", ggml_graph_n_nodes(m->graph), frames);
}

// overlapping stft frames of one channel, zero padded like the reference so step j covers samples around j * hop
static void spec_frames(const float * pcm, int channel, int64_t samples, int n_fft, int steps, float * out) {
    const int64_t left = n_fft / 2;
    for (int j = 0; j < steps; j++) {
        const int64_t start = (int64_t) j * SPEC_HOP - left;
        float *       dst   = out + (size_t) j * n_fft;
        for (int n = 0; n < n_fft; n++) {
            const int64_t i = start + n;
            dst[n]          = i >= 0 && i < samples ? pcm[i * 2 + channel] : 0.0f;
        }
    }
}

// one window of interleaved stereo, frames * 1920 samples, to [frames, latent]
static std::vector<float> spec_encoder_window(SpecEncoder * m, const float * pcm, int frames) {
    if (m->graph_frames != frames) {
        spec_encoder_build(m, frames);
    }
    const int64_t      samples = (int64_t) frames * SPEC_SAMPLES_PER_FRAME;
    const int          steps   = (int) (samples / SPEC_HOP);
    std::vector<float> a((size_t) 4096 * steps * 2), b((size_t) 960 * steps * 2);
    for (int c = 0; c < 2; c++) {
        spec_frames(pcm, c, samples, 4096, steps, a.data() + (size_t) c * 4096 * steps);
        spec_frames(pcm, c, samples, 960, steps, b.data() + (size_t) c * 960 * steps);
    }
    std::vector<int32_t> pos(frames);
    for (int i = 0; i < frames; i++) {
        pos[i] = i;
    }
    ggml_backend_tensor_set(m->frames_a, a.data(), 0, a.size() * sizeof(float));
    ggml_backend_tensor_set(m->frames_b, b.data(), 0, b.size() * sizeof(float));
    ggml_backend_tensor_set(m->positions, pos.data(), 0, pos.size() * sizeof(int32_t));
    ggml_backend_sched_graph_compute(m->sched, m->graph);
    std::vector<float> latent((size_t) frames * m->latent);
    ggml_backend_tensor_get(m->output, latent.data(), 0, latent.size() * sizeof(float));
    return latent;
}

// the reference's soft limiter for overs above 0.98, a 10 ms min filter then a 10 ms mean of the gain
static void spec_limit(std::vector<float> & pcm, int64_t samples) {
    float peak = 0.0f;
    for (float v : pcm) {
        peak = std::max(peak, std::fabs(v));
    }
    if (peak <= 0.98f) {
        return;
    }
    const int64_t      width = 480;
    std::vector<float> need(samples), low(samples);
    for (int64_t i = 0; i < samples; i++) {
        const float env = std::max(std::fabs(pcm[i * 2]), std::fabs(pcm[i * 2 + 1]));
        need[i]         = std::min(0.98f / std::max(env, 1e-9f), 1.0f);
    }
    std::deque<int64_t> q;
    for (int64_t i = 0, added = 0; i < samples; i++) {
        for (; added < samples && added <= i + width; added++) {
            while (!q.empty() && need[q.back()] >= need[added]) q.pop_back();
            q.push_back(added);
        }
        while (q.front() < i - width) q.pop_front();
        low[i] = need[q.front()];
    }
    std::vector<double> sum(samples + 1, 0.0);
    for (int64_t i = 0; i < samples; i++) {
        sum[i + 1] = sum[i] + low[i];
    }
    for (int64_t i = 0; i < samples; i++) {
        const int64_t a = std::max<int64_t>(0, i - width), b = std::min<int64_t>(samples, i + width + 1);
        const float   g = (float) ((sum[b] - sum[a]) / (double) (b - a));
        pcm[i * 2] *= g;
        pcm[i * 2 + 1] *= g;
    }
}

// interleaved stereo 48 khz to [frames, latent], 128 frame windows every 96 with linear crossfades like encode_track
static std::vector<float> spec_encoder_run(SpecEncoder * m, std::vector<float> pcm) {
    int64_t samples = (int64_t) pcm.size() / 2;
    spec_limit(pcm, samples);
    const int total = (int) std::max<int64_t>(1, (samples + SPEC_SAMPLES_PER_FRAME - 1) / SPEC_SAMPLES_PER_FRAME);
    pcm.resize((size_t) total * SPEC_SAMPLES_PER_FRAME * 2, 0.0f);
    const int L = m->latent;
    if (total <= SPEC_WINDOW) {
        return spec_encoder_window(m, pcm.data(), total);
    }
    const int          overlap = SPEC_WINDOW - SPEC_STRIDE;
    std::vector<float> out((size_t) total * L, 0.0f), weight(total, 0.0f), ramp(overlap);
    for (int i = 0; i < overlap; i++) {
        ramp[i] = (float) (i + 1) / (float) (overlap + 1);
    }
    for (int pos = 0;; pos += SPEC_STRIDE) {
        int start = pos, end = std::min(pos + SPEC_WINDOW, total);
        if (end - start < SPEC_WINDOW) {
            start = total - SPEC_WINDOW;
            end   = total;
        }
        std::vector<float> lat = spec_encoder_window(m, pcm.data() + (size_t) start * SPEC_SAMPLES_PER_FRAME * 2, SPEC_WINDOW);
        for (int t = 0; t < SPEC_WINDOW; t++) {
            float w = 1.0f;
            if (t < overlap && start > 0) w = ramp[t];
            if (t >= SPEC_WINDOW - overlap && end < total) w = ramp[SPEC_WINDOW - 1 - t];
            weight[start + t] += w;
            for (int c = 0; c < L; c++) {
                out[(size_t) (start + t) * L + c] += lat[(size_t) t * L + c] * w;
            }
        }
        if (end == total) {
            break;
        }
    }
    for (int t = 0; t < total; t++) {
        const float w = std::max(weight[t], 1e-6f);
        for (int c = 0; c < L; c++) {
            out[(size_t) t * L + c] /= w;
        }
    }
    return out;
}

static void spec_encoder_free(SpecEncoder * m) {
    if (!m->loaded) {
        return;
    }
    if (m->graph_ctx) {
        ggml_free(m->graph_ctx);
    }
    ggml_backend_sched_free(m->sched);
    wctx_free(&m->weights);
    backend_release(m->backends.backend, m->backends.cpu_backend);
    m->loaded = false;
}
