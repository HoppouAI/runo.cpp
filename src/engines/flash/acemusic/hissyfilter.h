#pragma once
// hissyfilter.h: mcnameface's Hissyfilter, a complex gain per stft cell that takes the flash decoder's high end hiss off

#include "backend.h"
#include "gguf-weights.h"
#include "istft.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <string>
#include <thread>
#include <vector>

struct HissyBlock {
    struct ggml_tensor *norm_w, *norm_b, *conv_w, *conv_b, *mix_w, *mix_b;
    int                 dt, df;
};

struct Hissyfilter {
    struct ggml_tensor *    inp_w, *inp_b, *out_w, *out_b;
    std::vector<HissyBlock> blocks;

    BackendPair           backends;
    ggml_backend_sched_t  sched = NULL;
    WeightCtx             weights;
    struct ggml_context * graph_ctx = NULL;
    std::vector<uint8_t>  graph_memory;
    struct ggml_cgraph *  graph  = NULL;
    struct ggml_tensor *  input  = NULL, *output = NULL;
    int                   graph_frames = 0;
    ISTFT                 fft;
    bool                  loaded = false;
};

static const int HISSY_N = 4096, HISSY_HOP = 480, HISSY_BINS = 2049;

static bool hissy_load(Hissyfilter * m, const char * path) {
    GGUFModel gf = {};
    if (!gf_load(&gf, path)) {
        return false;
    }
    const int blocks = (int) gf_get_u32(gf, "hissy.blocks");
    m->backends      = backend_init("Hissyfilter");
    m->sched         = backend_sched_new(m->backends, 1024);
    wctx_init(&m->weights, 128);
    auto load = [&](const std::string & name) {
        return gf_load_tensor(&m->weights, gf, name);
    };
    m->inp_w = load("inp.weight");
    m->inp_b = load("inp.bias");
    m->out_w = load("out.weight");
    m->out_b = load("out.bias");
    // (time, frequency) dilations of the reference's blocks
    static const int dil[10][2] = { { 1, 1 }, { 2, 1 }, { 4, 2 }, { 8, 1 }, { 16, 4 }, { 1, 2 }, { 2, 1 }, { 4, 1 }, { 8, 2 }, { 16, 1 } };
    if (blocks != 10) {
        fprintf(stderr, "[Hissyfilter] unexpected block count %d in %s\n", blocks, path);
        gf_close(&gf);
        return false;
    }
    for (int i = 0; i < blocks; i++) {
        const std::string p = "block." + std::to_string(i) + ".";
        HissyBlock        b;
        b.norm_w = load(p + "norm.weight");
        b.norm_b = load(p + "norm.bias");
        b.conv_w = load(p + "conv.weight");
        b.conv_b = load(p + "conv.bias");
        b.mix_w  = load(p + "mix.weight");
        b.mix_b  = load(p + "mix.bias");
        b.dt     = dil[i][0];
        b.df     = dil[i][1];
        m->blocks.push_back(b);
    }
    if (!wctx_alloc(&m->weights, m->backends.backend)) {
        gf_close(&gf);
        return false;
    }
    gf_close(&gf);
    m->fft    = istft_new(HISSY_N, HISSY_HOP);
    m->loaded = true;
    return true;
}

// x is [time, frequency, channels]
static struct ggml_tensor * hissy_conv(struct ggml_context * ctx, struct ggml_tensor * w, struct ggml_tensor * b, struct ggml_tensor * x, int pt, int pf, int dt, int df) {
    struct ggml_tensor * y = ggml_conv_2d_direct(ctx, w, ggml_reshape_4d(ctx, x, x->ne[0], x->ne[1], x->ne[2], 1), 1, 1, pt, pf, dt, df);
    y                      = ggml_reshape_3d(ctx, y, y->ne[0], y->ne[1], y->ne[2]);
    return ggml_add(ctx, y, ggml_reshape_3d(ctx, b, 1, 1, b->ne[0]));
}

static void hissy_build(Hissyfilter * m, int frames) {
    if (m->graph_ctx) {
        ggml_backend_sched_reset(m->sched);
        ggml_free(m->graph_ctx);
    }
    m->graph_memory.resize(ggml_tensor_overhead() * 1024 + ggml_graph_overhead_custom(1024, false));
    struct ggml_init_params params = { m->graph_memory.size(), m->graph_memory.data(), true };
    struct ggml_context *   ctx    = ggml_init(params);
    m->input                       = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, frames, HISSY_BINS, 6);
    ggml_set_input(m->input);
    struct ggml_tensor * h = hissy_conv(ctx, m->inp_w, m->inp_b, m->input, 1, 1, 1, 1);
    for (const HissyBlock & b : m->blocks) {
        // layer norm over the channels of each cell
        struct ggml_tensor * n = ggml_cont(ctx, ggml_permute(ctx, h, 1, 2, 0, 3));
        n                      = ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, n, 1e-5f), b.norm_w), b.norm_b);
        n                      = ggml_cont(ctx, ggml_permute(ctx, n, 2, 0, 1, 3));
        n                      = ggml_gelu_erf(ctx, hissy_conv(ctx, b.conv_w, b.conv_b, n, b.dt, b.df, b.dt, b.df));
        h                      = ggml_add(ctx, h, hissy_conv(ctx, b.mix_w, b.mix_b, n, 0, 0, 1, 1));
    }
    m->output = hissy_conv(ctx, m->out_w, m->out_b, h, 1, 1, 1, 1);
    ggml_set_output(m->output);
    m->graph = ggml_new_graph_custom(ctx, 1024, false);
    ggml_build_forward_expand(m->graph, m->output);
    if (!ggml_backend_sched_alloc_graph(m->sched, m->graph)) {
        fprintf(stderr, "[Hissyfilter] FATAL: graph allocation failed for %d frames\n", frames);
        runo::fatal();
    }
    m->graph_ctx    = ctx;
    m->graph_frames = frames;
}

typedef std::complex<double> hissyc;

// one pass over [2, n] mid and side, torch.stft(center=True) with its default reflect padding, both channels per complex fft
static void hissy_pass(Hissyfilter * m, std::vector<float> & mid, std::vector<float> & side, float strength) {
    const int64_t n      = (int64_t) mid.size();
    const int     frames = (int) (1 + n / HISSY_HOP);
    const int     N = HISSY_N, B = HISSY_BINS;
    const int     workers = std::max(1, std::min(8, (int) std::thread::hardware_concurrency()));
    std::vector<hissyc> sm((size_t) frames * B), ss((size_t) frames * B);
    auto                reflect = [&](int64_t i) {
        if (i < 0) i = -i;
        if (i >= n) i = 2 * (n - 1) - i;
        return i;
    };
    auto parallel = [&](auto fn) {
        std::vector<std::thread> pool;
        for (int w = 1; w < workers; w++) pool.emplace_back(fn, w);
        fn(0);
        for (std::thread & t : pool) t.join();
    };
    parallel([&](int first) {
        std::vector<hissyc> buf(N);
        for (int j = first; j < frames; j += workers) {
            for (int i = 0; i < N; i++) {
                const int64_t s = reflect((int64_t) j * HISSY_HOP - N / 2 + i);
                buf[i]          = hissyc(mid[s] * m->fft.window[i], side[s] * m->fft.window[i]);
            }
            istft_inverse_fft(m->fft, buf);
            for (int k = 0; k < B; k++) {
                const hissyc zk = std::conj(buf[k]), zn = std::conj(buf[(N - k) % N]);
                sm[(size_t) j * B + k] = (zk + std::conj(zn)) * 0.5;
                ss[(size_t) j * B + k] = (zk - std::conj(zn)) * hissyc(0.0, 0.5);
            }
        }
    });

    std::vector<float> x((size_t) 6 * B * frames);
    const size_t       plane = (size_t) B * frames;
    parallel([&](int first) {
        for (int j = first; j < frames; j += workers) {
            for (int k = 0; k < B; k++) {
                const hissyc v[2] = { sm[(size_t) j * B + k], ss[(size_t) j * B + k] };
                for (int c = 0; c < 2; c++) {
                    const double mag  = std::abs(v[c]);
                    const hissyc comp = v[c] / std::pow(mag + 1e-5, 0.7);
                    const size_t at   = (size_t) k * frames + j;
                    x[(size_t) c * plane + at]       = (float) comp.real();
                    x[(size_t) (2 + c) * plane + at] = (float) comp.imag();
                    x[(size_t) (4 + c) * plane + at] = (float) (std::log(mag + 1e-5) * 0.2);
                }
            }
        }
    });
    if (m->graph_frames != frames) {
        hissy_build(m, frames);
    }
    ggml_backend_tensor_set(m->input, x.data(), 0, x.size() * sizeof(float));
    ggml_backend_sched_graph_compute(m->sched, m->graph);
    std::vector<float> g((size_t) 4 * plane);
    ggml_backend_tensor_get(m->output, g.data(), 0, g.size() * sizeof(float));

    // gain 1 + delta per cell, strength scales it in polar form, then the inverse stft with the nyquist bin kept
    std::vector<float> * outs[2] = { &mid, &side };
    for (int c = 0; c < 2; c++) {
        std::vector<hissyc> & spec = c == 0 ? sm : ss;
        std::vector<double>   sum((size_t) N + (size_t) HISSY_HOP * (frames - 1), 0.0), env(sum.size(), 0.0), win((size_t) frames * N);
        parallel([&](int first) {
            std::vector<hissyc> buf(N);
            for (int j = first; j < frames; j += workers) {
                for (int k = 0; k < B; k++) {
                    const size_t at = (size_t) k * frames + j;
                    hissyc       gain(1.0 + g[(size_t) c * plane + at], g[(size_t) (2 + c) * plane + at]);
                    if (strength != 1.0f) gain = std::polar(std::pow(std::abs(gain) + 1e-8, (double) strength), std::arg(gain) * strength);
                    buf[k] = spec[(size_t) j * B + k] * gain;
                }
                buf[0]     = hissyc(buf[0].real(), 0.0);
                buf[N / 2] = hissyc(buf[N / 2].real(), 0.0);
                for (int k = 1; k < N / 2; k++) buf[N - k] = std::conj(buf[k]);
                istft_inverse_fft(m->fft, buf);
                for (int i = 0; i < N; i++) win[(size_t) j * N + i] = buf[i].real() / N * m->fft.window[i];
            }
        });
        for (int j = 0; j < frames; j++) {
            for (int i = 0; i < N; i++) {
                sum[(size_t) j * HISSY_HOP + i] += win[(size_t) j * N + i];
                env[(size_t) j * HISSY_HOP + i] += m->fft.window[i] * m->fft.window[i];
            }
        }
        for (int64_t i = 0; i < n; i++) {
            const double e   = env[(size_t) (i + N / 2)];
            (*outs[c])[i] = (float) (e > 1e-11 ? sum[(size_t) (i + N / 2)] / e : 0.0);
        }
    }
}

// drops the graph and its work buffers so the filter holds only its weights between songs
static void hissy_release(Hissyfilter * m) {
    if (m->graph_ctx) {
        fprintf(stderr, "[Hissyfilter] released %.0f MB of work buffers\n", (double) ggml_backend_sched_get_buffer_size(m->sched, m->backends.backend) / 1048576.0);
        ggml_free(m->graph_ctx);
        m->graph_ctx = NULL;
    }
    ggml_backend_sched_free(m->sched);
    m->sched        = backend_sched_new(m->backends, 1024);
    m->graph_frames = 0;
}

static void hissy_run_chunks(Hissyfilter * m, std::vector<float> & pcm, float strength, double chunk_s);

// interleaved stereo 48 khz in place, chunks with the reference's 0.75 s margins and 0.5 s crossfades
static void hissy_run(Hissyfilter * m, std::vector<float> & pcm, float strength, double chunk_s = 8.0) {
    hissy_run_chunks(m, pcm, strength, chunk_s);
    hissy_release(m);
}

static void hissy_run_chunks(Hissyfilter * m, std::vector<float> & pcm, float strength, double chunk_s) {
    const int64_t n = (int64_t) pcm.size() / 2;
    if (n <= HISSY_N || strength <= 0.0f) {
        return;
    }
    const int64_t margin = (int64_t) (0.75 * 48000), fade = (int64_t) (0.5 * 48000), o = 2 * margin + fade;
    const int64_t c = std::max<int64_t>((int64_t) (chunk_s * 48000), o + 48000);
    auto          pass = [&](int64_t s, int64_t e, std::vector<float> & l, std::vector<float> & r) {
        std::vector<float> mid(e - s), side(e - s);
        for (int64_t i = s; i < e; i++) {
            mid[i - s]  = (pcm[i * 2] + pcm[i * 2 + 1]) * 0.5f;
            side[i - s] = (pcm[i * 2] - pcm[i * 2 + 1]) * 0.5f;
        }
        hissy_pass(m, mid, side, strength);
        l.resize(e - s);
        r.resize(e - s);
        for (int64_t i = 0; i < e - s; i++) {
            l[i] = mid[i] + side[i];
            r[i] = mid[i] - side[i];
        }
    };
    std::vector<float> l, r;
    if (n <= c) {
        pass(0, n, l, r);
        for (int64_t i = 0; i < n; i++) {
            pcm[i * 2]     = l[i];
            pcm[i * 2 + 1] = r[i];
        }
        return;
    }
    std::vector<double> out((size_t) n * 2, 0.0), wsum(n, 0.0);
    for (int64_t s = 0; s < n; s += c - o) {
        const int64_t e = std::min(n, s + c);
        if (e - s < o + fade && s > 0) s = std::max<int64_t>(0, e - c);
        pass(s, e, l, r);
        for (int64_t i = 0; i < e - s; i++) {
            double w = 1.0;
            if (s > 0) w = i < margin ? 0.0 : i < margin + fade ? (double) (i - margin) / (fade - 1) : w;
            if (e < n) {
                const int64_t back = e - s - 1 - i;
                if (back < margin) w = 0.0;
                else if (back < margin + fade) w = std::min(w, (double) (back - margin) / (fade - 1));
            }
            out[(size_t) (s + i) * 2] += l[i] * w;
            out[(size_t) (s + i) * 2 + 1] += r[i] * w;
            wsum[s + i] += w;
        }
        if (e == n) break;
    }
    for (int64_t i = 0; i < n; i++) {
        const double w = std::max(wsum[i], 1e-6);
        pcm[i * 2]     = (float) (out[(size_t) i * 2] / w);
        pcm[i * 2 + 1] = (float) (out[(size_t) i * 2 + 1] / w);
    }
}

static void hissy_free(Hissyfilter * m) {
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
