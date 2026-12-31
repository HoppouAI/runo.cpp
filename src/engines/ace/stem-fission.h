#pragma once
// stem-fission.h: meta's stem fission stem separation and vocal dereverb via ggml

#include "bs-roformer.h"

#include <array>
#include <atomic>

#define SF_RATE     44100
#define SF_CHUNK    (8 * SF_RATE)
#define SF_NFFT     2048
#define SF_HOP      441
#define SF_BINS     (SF_NFFT / 2 + 1)
#define SF_FRAMES   (SF_CHUNK / SF_HOP + 1)
#define SF_HEAD     64
#define SF_CH       2
#define SF_FEAT     1024
#define SF_ENC_RATE 24000
#define SF_ENC_NFFT 1024
#define SF_ENC_HOP  240
#define SF_MELS     128
#define SF_PATCH_T  4
#define SF_PATCH_F  16
#define SF_PATCHES  (SF_MELS / SF_PATCH_F)

struct SFConfig {
    int                      enc_dim, enc_depth, enc_heads;
    bool                     loudest, extend;
    int                      dim, heads, bands, sdim, sheads, passes, num_overlap, sample_rate, depth;
    std::vector<int>         strides;
    std::vector<std::string> stems;
    std::string              residual, name;
};

struct SFLin {
    ggml_tensor *w, *b;
};

struct SFEncBlock {
    ggml_tensor *an, *an_b, *fn, *fn_b;
    SFLin        qkv, out, up, down;
};

struct SFBlock {
    ggml_tensor *an, *gain, *bias, *cn1, *cn2, *fn, *norm;
    SFLin        qkv, gate, out, cp1, dw, cp2, up, down;
    // all but the bias and the conv in one int8 buffer, on cards that run the whole block as one op
    ggml_tensor * pack;
};

struct SFSpectral {
    ggml_tensor *query, *bias, *norm, *ff_norm, *in_norm, *out_norm;
    SFLin        in, out, kv, proj, up, down;
};

struct SFAdapter {
    ggml_tensor * mix_b;
    SFLin         in, out, dw;
};

struct SFScale {
    ggml_tensor * norm;
    SFLin         dw, proj, up;
};

struct SFSeparator {
    ggml_tensor *          pass, *mix;
    SFSpectral             enc, dec;
    std::vector<SFBlock>   time, band;
    std::vector<SFAdapter> ad;
    std::vector<SFScale>   scale;
    // first stem of the model this one makes and how many
    int                    stem0, n_stems;
    // encoder features projected for each layer, on the gpu between the two graphs
    std::vector<ggml_tensor *> res;
};

struct SFModel {
    SFConfig                 cfg;
    ggml_tensor *            patch, *patch_b, *patch_norm, *patch_norm_b, *enc_norm, *enc_norm_b;
    std::vector<SFEncBlock>  enc;
    std::vector<SFSeparator> seps;
    std::vector<float>       mel, window, enc_window, resample;
    std::vector<int>         mel_lo, mel_hi;
    int                      outputs, inputs, masks;

    ggml_context *        state_ctx;
    ggml_backend_buffer_t state_buf;
    ggml_tensor *         x, *turn;

    BSRHostBuf raw[4], up;

    ggml_backend_t       backend, cpu_backend;
    ggml_backend_sched_t sched;
    WeightCtx            wctx;
};

static bool sf_is_file(const char * path) {
    struct gguf_init_params params = { true, nullptr };
    struct gguf_context *   g      = gguf_init_from_file(path, params);
    if (!g) {
        return false;
    }
    int64_t k  = gguf_find_key(g, "general.architecture");
    bool    ok = k >= 0 && !strcmp(gguf_get_val_str(g, k), "stem-fission");
    gguf_free(g);
    return ok;
}

static bool sf_read_config(const GGUFModel & gf, SFConfig & c) {
    c.enc_dim     = (int) gf_get_u32(gf, "sf.enc.dim");
    c.enc_depth   = (int) gf_get_u32(gf, "sf.enc.depth");
    c.enc_heads   = (int) gf_get_u32(gf, "sf.enc.heads");
    c.loudest     = gf_get_bool(gf, "sf.enc.loudest");
    c.extend      = gf_get_bool(gf, "sf.extend_edges");
    c.dim         = (int) gf_get_u32(gf, "sf.dim");
    c.heads       = (int) gf_get_u32(gf, "sf.heads");
    c.bands       = (int) gf_get_u32(gf, "sf.bands");
    c.sdim        = (int) gf_get_u32(gf, "sf.spectral_dim");
    c.sheads      = (int) gf_get_u32(gf, "sf.spectral_heads");
    c.passes      = (int) gf_get_u32(gf, "sf.passes");
    c.num_overlap = (std::max)(1, (int) gf_get_u32(gf, "sf.num_overlap"));
    c.sample_rate = SF_RATE;
    c.residual    = gf_get_str(gf, "sf.residual");
    c.name        = gf_get_str(gf, "general.name");
    int64_t ks = gguf_find_key(gf.gguf, "sf.stems"), kt = gguf_find_key(gf.gguf, "sf.strides");
    if (ks < 0 || kt < 0 || !c.dim || !c.enc_dim) {
        return false;
    }
    for (size_t i = 0; i < gguf_get_arr_n(gf.gguf, ks); i++) {
        c.stems.push_back(gguf_get_arr_str(gf.gguf, ks, i));
    }
    const int32_t * s = (const int32_t *) gguf_get_arr_data(gf.gguf, kt);
    c.strides.assign(s, s + gguf_get_arr_n(gf.gguf, kt));
    c.depth = (int) c.strides.size();
    return true;
}

static void sf_free(SFModel * m) {
    for (auto & r : m->raw) {
        r.release();
    }
    m->up.release();
    if (m->sched) {
        ggml_backend_sched_free(m->sched);
    }
    if (m->state_buf) {
        ggml_backend_buffer_free(m->state_buf);
    }
    if (m->state_ctx) {
        ggml_free(m->state_ctx);
    }
    wctx_free(&m->wctx);
    if (m->backend) {
        backend_release(m->backend, m->cpu_backend);
    }
    *m = {};
}

static size_t sf_weight_bytes(const SFModel * m) {
    return (m->wctx.buffer ? ggml_backend_buffer_get_size(m->wctx.buffer) : 0) +
           (m->state_buf ? ggml_backend_buffer_get_size(m->state_buf) : 0);
}

#define SF_MAX_NODES 32768

// whether the card takes a separator block as one int8 op
static bool sf_can_pack(const SFModel * m) {
    const SFConfig & c   = m->cfg;
    const char *     env = getenv("RUNO_STEM_INT8");
    if ((env && !strcmp(env, "0")) || c.dim % 128 || c.dim > 512 || c.heads % 2) {
        return false;
    }
    ggml_context * ctx  = ggml_init({ 8 * ggml_tensor_overhead(), NULL, true });
    ggml_tensor *  x    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c.dim, 1);
    ggml_tensor *  pack = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, (int64_t) ggml_axial_pack(NULL, c.dim, c.heads, NULL));
    ggml_tensor *  turn = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2, SF_HEAD / 2, 1);
    bool ok = ggml_backend_supports_op(m->backend, ggml_axial_block(ctx, x, pack, turn, NULL, c.heads, 1, 1, 1, 1, GGML_AXIAL_ATTN | GGML_AXIAL_FF));
    ggml_free(ctx);
    return ok;
}

static void sf_pack(const SFModel * m, const GGUFModel & gf, const std::string & d, void * dst) {
    std::vector<std::vector<float>> keep;
    auto get = [&](const char * name) -> const float * {
        const ggml_tensor * t = ggml_get_tensor(gf.meta, (d + name).c_str());
        if (!t) {
            return nullptr;
        }
        const void * p = gf_get_data(gf, (d + name).c_str());
        if (t->type == GGML_TYPE_F32) {
            return (const float *) p;
        }
        keep.emplace_back(ggml_nelements(t));
        ggml_get_type_traits(t->type)->to_float(p, keep.back().data(), ggml_nelements(t));
        return keep.back().data();
    };
    const ggml_axial_weights w = { get("an"), get("gate"), get("gate_b"), get("gain"), get("qkv"),  get("out"),
                                   get("fn"), get("up"),   get("up_b"),   get("down"), get("down_b"), get("norm") };
    ggml_axial_pack(&w, m->cfg.dim, m->cfg.heads, dst);
}

static bool sf_load(SFModel * m, const char * path) {
    *m = {};
    GGUFModel gf;
    if (!gf_load(&gf, path)) {
        return false;
    }
    SFConfig & c = m->cfg;
    if (strcmp(gf_get_str(gf, "general.architecture"), "stem-fission") != 0 || !sf_read_config(gf, c)) {
        fprintf(stderr, "[SF] FATAL: %s is not a stem fission gguf\n", path);
        gf_close(&gf);
        return false;
    }
    BackendPair bp = backend_init("StemFission");
    m->backend     = bp.backend;
    m->cpu_backend = bp.cpu_backend;
    m->sched       = backend_sched_new(bp, SF_MAX_NODES);
    wctx_init(&m->wctx, (int) gguf_get_n_tensors(gf.gguf) + 8);

    auto big = [&](const std::string & n) { return gf_try_load_tensor(&m->wctx, gf, n); };
    auto f32 = [&](const std::string & n) {
        return gguf_find_tensor(gf.gguf, n.c_str()) < 0 ? nullptr : gf_load_tensor_f32(&m->wctx, gf, n);
    };
    auto lin = [&](const std::string & n) { return SFLin{ big(n), f32(n + "_b") }; };

    m->patch        = big("enc.patch");
    m->patch_b      = f32("enc.patch_b");
    m->patch_norm   = f32("enc.patch_norm");
    m->patch_norm_b = f32("enc.patch_norm_b");
    m->enc_norm     = f32("enc.norm");
    m->enc_norm_b   = f32("enc.norm_b");
    for (int i = 0; i < c.enc_depth; i++) {
        std::string p = "enc." + std::to_string(i) + ".";
        m->enc.push_back({ f32(p + "an"), f32(p + "an_b"), f32(p + "fn"), f32(p + "fn_b"), lin(p + "qkv"), lin(p + "out"),
                           lin(p + "up"), lin(p + "down") });
    }
    int n_seps = (int) gf_get_u32(gf, "sf.separators"), scales = 0;
    for (int s : c.strides) {
        while ((1 << scales) < s) {
            scales++;
        }
    }
    const bool                                  packed = sf_can_pack(m);
    std::vector<std::pair<std::string, void *>> packs;
    for (int n = 0; n < n_seps; n++) {
        SFSeparator s = {};
        std::string p = "sep." + std::to_string(n) + ".";
        s.pass        = f32(p + "pass");
        s.mix         = f32(p + "mix");
        s.n_stems     = (int) c.stems.size() / n_seps;
        s.stem0       = n * s.n_stems;
        for (int side = 0; side < 2; side++) {
            std::string  d = p + (side ? "dec." : "enc.");
            SFSpectral & e = side ? s.dec : s.enc;
            e = { f32(d + "query"),    big(d + "bias"), f32(d + "norm"), f32(d + "ff_norm"), f32(d + "in_norm"), f32(d + "out_norm"),
                  lin(d + "in"),       lin(d + "out"),  lin(d + "kv"),   lin(d + "proj"),    lin(d + "up"),      lin(d + "down") };
        }
        for (int i = 0; i < c.depth; i++) {
            for (int axis = 0; axis < 2; axis++) {
                std::string d = p + std::to_string(i) + (axis ? ".b." : ".t.");
                SFBlock     b = {};
                b.bias        = big(d + "bias");
                b.cn1         = f32(d + "cn1");
                b.cn2         = f32(d + "cn2");
                b.cp1         = lin(d + "cp1");
                b.dw          = lin(d + "dw");
                b.cp2         = lin(d + "cp2");
                if (packed) {
                    const size_t bytes = ggml_axial_pack(NULL, c.dim, c.heads, NULL);
                    b.pack             = ggml_new_tensor_1d(m->wctx.ctx, GGML_TYPE_I8, (int64_t) bytes);
                    m->wctx.staging.emplace_back(new float[bytes / sizeof(float)]);
                    m->wctx.pending.push_back({ b.pack, m->wctx.staging.back().get(), bytes, 0 });
                    packs.push_back({ d, m->wctx.staging.back().get() });
                } else {
                    b.an   = f32(d + "an");
                    b.gain = f32(d + "gain");
                    b.fn   = f32(d + "fn");
                    b.norm = f32(d + "norm");
                    b.qkv  = lin(d + "qkv");
                    b.gate = lin(d + "gate");
                    b.out  = lin(d + "out");
                    b.up   = lin(d + "up");
                    b.down = lin(d + "down");
                }
                (axis ? s.band : s.time).push_back(b);
            }
        }
        for (int i = 0; i <= c.depth; i++) {
            std::string d = p + "ad." + std::to_string(i) + ".";
            s.ad.push_back({ f32(d + "mix_b"), lin(d + "in"), lin(d + "out"), lin(d + "dw") });
        }
        for (int i = 0; i < scales; i++) {
            std::string d = p + "down." + std::to_string(i) + ".";
            s.scale.push_back({ f32(d + "norm"), lin(d + "dw"), lin(d + "proj"), lin(p + "up." + std::to_string(i) + ".proj") });
        }
        m->seps.push_back(s);
    }
    if (!packs.empty()) {
        std::atomic<size_t>      next{ 0 };
        std::vector<std::thread> th;
        for (int i = (std::max)(1, (std::min)((int) std::thread::hardware_concurrency(), 16)); i > 0; i--) {
            th.emplace_back([&] {
                for (size_t k; (k = next++) < packs.size();) {
                    sf_pack(m, gf, packs[k].first, packs[k].second);
                }
            });
        }
        for (auto & t : th) {
            t.join();
        }
    }
    int per_sep = m->seps[0].n_stems;
    m->outputs  = c.passes ? per_sep + 1 : per_sep;
    m->inputs   = c.passes ? m->outputs : 1;
    m->masks    = 2 * SF_CH * m->inputs * m->outputs;

    const float * mel = (const float *) gf_get_data(gf, "enc.mel");
    bool          ok  = mel && wctx_alloc(&m->wctx, m->backend);
    if (ok) {
        const int nb = SF_ENC_NFFT / 2 + 1;
        m->mel.assign(mel, mel + (size_t) nb * SF_MELS);
        for (int i = 0; i < SF_MELS; i++) {
            int lo = nb, hi = 0;
            for (int k = 0; k < nb; k++) {
                if (mel[(size_t) i * nb + k] != 0.0f) {
                    lo = (std::min)(lo, k);
                    hi = k + 1;
                }
            }
            m->mel_lo.push_back((std::min)(lo, hi));
            m->mel_hi.push_back(hi);
        }
    }
    gf_close(&gf);
    if (!ok) {
        return false;
    }

    m->state_ctx = ggml_init({ ggml_tensor_overhead() * (size_t) (n_seps * (c.depth + 1) + 4), NULL, true });
    m->x         = ggml_new_tensor_3d(m->state_ctx, GGML_TYPE_F32, c.dim, c.bands, SF_FRAMES);
    m->turn      = ggml_new_tensor_3d(m->state_ctx, GGML_TYPE_F32, 2, SF_HEAD / 2, (std::max)(c.bands, SF_FRAMES));
    for (auto & s : m->seps) {
        for (int i = 0; i <= c.depth; i++) {
            int stride = i ? c.strides[i - 1] : 1;
            s.res.push_back(ggml_new_tensor_3d(m->state_ctx, GGML_TYPE_F32, c.dim, 1, (SF_FRAMES + stride - 1) / stride));
        }
    }
    m->state_buf = ggml_backend_alloc_ctx_tensors(m->state_ctx, m->backend);
    if (!m->state_buf) {
        fprintf(stderr, "[SF] FATAL: not enough memory for the working buffers\n");
        return false;
    }
    std::vector<float> turn(ggml_nelements(m->turn));
    for (size_t i = 0; i < turn.size() / 2; i++) {
        const double a  = (double) (i / (SF_HEAD / 2)) * pow(10000.0, -(double) (i % (SF_HEAD / 2)) / (SF_HEAD / 2));
        turn[2 * i]     = (float) cos(a);
        turn[2 * i + 1] = (float) sin(a);
    }
    ggml_backend_tensor_set(m->turn, turn.data(), 0, ggml_nbytes(m->turn));

    auto hann = [](int n) {
        std::vector<float> w(n);
        for (int i = 0; i < n; i++) {
            w[i] = (float) (0.5 - 0.5 * cos(2.0 * M_PI * i / n));
        }
        return w;
    };
    m->window     = hann(SF_NFFT);
    m->enc_window = hann(SF_ENC_NFFT);

    // torchaudio's default 44.1k to 24k kernel, 147 samples in for 80 out
    m->resample.resize(80 * 171);
    for (int j = 0; j < 80; j++) {
        for (int i = 0; i < 171; i++) {
            double t = (-(double) j / 80 + (double) (i - 12) / 147) * 79.2;
            t        = (std::min)((std::max)(t, -6.0), 6.0);
            double w = cos(t * M_PI / 12.0), a = t * M_PI;
            m->resample[(size_t) j * 171 + i] = (float) ((a == 0.0 ? 1.0 : sin(a) / a) * w * w * 79.2 / 147);
        }
    }
    fprintf(stderr, "[SF] %s: encoder %d x %d, %d separator%s, dim %d, %d bands, %d pass%s, weights %.0f MB\n", c.name.c_str(),
            c.enc_dim, c.enc_depth, n_seps, n_seps > 1 ? "s" : "", c.dim, c.bands, (std::max)(1, c.passes),
            c.passes > 1 ? "es" : "", ggml_backend_buffer_get_size(m->wctx.buffer) / 1048576.0);
    return true;
}

// cpu side

// stereo chunk [ch][len] at 44.1k to normalized log mel patches [steps][patches][64], returns the steps
static int sf_patches(const SFModel * m, const BSRFFT & fft, const float * in, size_t stride, int len, std::vector<float> & out) {
    const float *      l = in, *r = in + stride;
    std::vector<float> mono(len);
    if (m->cfg.loudest) {
        double el = 0, er = 0;
        for (int i = 0; i < len; i++) {
            el += (double) l[i] * l[i];
            er += (double) r[i] * r[i];
        }
        memcpy(mono.data(), er > el ? r : l, (size_t) len * sizeof(float));
    } else {
        for (int i = 0; i < len; i++) {
            mono[i] = 0.5f * (l[i] + r[i]);
        }
    }
    const int          n  = (int) (((int64_t) 80 * len + 146) / 147), step = SF_PATCH_T * SF_ENC_HOP;
    const int          nl = (std::max)(n, step), pad = (SF_ENC_NFFT - SF_ENC_HOP) / 2;
    std::vector<float> a((size_t) nl + 2 * pad, 0.0f);
    bsr_parallel(n, [&](int i0, int i1) {
        for (int i = i0; i < i1; i++) {
            const int     base = i / 80 * 147 - 12;
            const float * k    = m->resample.data() + (size_t) (i % 80) * 171;
            float         s    = 0.0f;
            for (int j = (std::max)(0, -base), e = (std::min)(171, len - base); j < e; j++) {
                s += mono[base + j] * k[j];
            }
            a[pad + i] = s;
        }
    });
    for (int i = 0; i < pad; i++) {
        a[pad - 1 - i]  = a[pad + 1 + i];
        a[pad + nl + i] = a[pad + nl - 2 - i];
    }
    const int steps = nl / SF_ENC_HOP / SF_PATCH_T, frames = steps * SF_PATCH_T, nb = SF_ENC_NFFT / 2 + 1;
    out.resize((size_t) steps * SF_PATCHES * SF_PATCH_T * SF_PATCH_F);
    bsr_parallel(frames, [&](int t0, int t1) {
        std::vector<std::complex<float>> z(SF_ENC_NFFT);
        std::vector<float>               mag(nb);
        for (int t = t0; t < t1; t++) {
            const float * src = a.data() + (size_t) t * SF_ENC_HOP;
            for (int i = 0; i < SF_ENC_NFFT; i++) {
                z[i] = { src[i] * m->enc_window[i], 0.0f };
            }
            fft.run(z.data(), false);
            for (int k = 0; k < nb; k++) {
                mag[k] = sqrtf(z[k].real() * z[k].real() + z[k].imag() * z[k].imag() + 1e-9f);
            }
            for (int b = 0; b < SF_MELS; b++) {
                const float * w = m->mel.data() + (size_t) b * nb;
                float         s = 0.0f;
                for (int k = m->mel_lo[b]; k < m->mel_hi[b]; k++) {
                    s += mag[k] * w[k];
                }
                s = (logf((std::max)(s, 1e-5f)) + 4.089994845986366f) / 2.0242277159094813f;
                out[(((size_t) (t / SF_PATCH_T) * SF_PATCHES + b / SF_PATCH_F) * SF_PATCH_T + t % SF_PATCH_T) * SF_PATCH_F +
                    b % SF_PATCH_F] = s;
            }
        }
    });
    return steps;
}

// one stereo chunk [ch][SF_CHUNK] to spec[re/im + 2 * ch][frame][bin]
static void sf_stft(const SFModel * m, const BSRFFT & fft, const float * in, float gain, float * spec) {
    const int    N = SF_NFFT, half = N / 2, len = SF_CHUNK;
    const size_t plane = (size_t) SF_FRAMES * SF_BINS;
    bsr_parallel(SF_FRAMES, [&](int t0, int t1) {
        std::vector<std::complex<float>> z(N);
        for (int t = t0; t < t1; t++) {
            int start = t * SF_HOP - half;
            for (int i = 0; i < N; i++) {
                int p = start + i;
                p     = p < 0 ? -p : p >= len ? 2 * (len - 1) - p : p;
                float w = m->window[i] * gain;
                z[i]    = { in[p] * w, in[len + p] * w };
            }
            fft.run(z.data(), false);
            float * o = spec + (size_t) t * SF_BINS;
            for (int k = 0; k < SF_BINS; k++) {
                std::complex<float> a = z[k], b = std::conj(z[(N - k) % N]);
                std::complex<float> l = (a + b) * 0.5f, r = (a - b) * std::complex<float>(0.0f, -0.5f);
                o[k]             = l.real();
                o[plane + k]     = l.imag();
                o[2 * plane + k] = r.real();
                o[3 * plane + k] = r.imag();
            }
        }
    });
}

// masks times the inputs' spectra, back to one stereo chunk [ch][SF_CHUNK] for output o, mask(t, plane) points at a row of bins
template <typename Fn> static void sf_istft(const SFModel * m, const BSRFFT & fft, const float * spec, Fn mask, int o, float * out) {
    const int          N = SF_NFFT, I = m->inputs, O = m->outputs;
    const size_t       plane = (size_t) SF_FRAMES * SF_BINS;
    std::vector<float> frame((size_t) SF_FRAMES * N * 2);
    bsr_parallel(SF_FRAMES, [&](int t0, int t1) {
        std::vector<std::complex<float>> z(N), s(SF_BINS * SF_CH);
        for (int t = t0; t < t1; t++) {
            std::fill(s.begin(), s.end(), std::complex<float>(0.0f, 0.0f));
            for (int i = 0; i < I; i++) {
                for (int ch = 0; ch < SF_CH; ch++) {
                    const float *         mr = mask(t, (o * I + i) * SF_CH + ch), *mi = mask(t, ((O + o) * I + i) * SF_CH + ch);
                    const float *         sr = spec + (size_t) (i * SF_CH + ch) * 2 * plane + (size_t) t * SF_BINS;
                    const float *         si = sr + plane;
                    std::complex<float> * d  = s.data() + (size_t) ch * SF_BINS;
                    for (int k = 0; k < SF_BINS; k++) {
                        d[k] += std::complex<float>(mr[k] * sr[k] - mi[k] * si[k], mr[k] * si[k] + mi[k] * sr[k]);
                    }
                }
            }
            for (int k = 0; k < SF_BINS; k++) {
                bool                edge = k == 0 || k == N / 2;
                std::complex<float> l = s[k], r = s[SF_BINS + k];
                if (edge) {
                    z[k] = { l.real(), r.real() };
                } else {
                    z[k]     = { l.real() - r.imag(), l.imag() + r.real() };
                    z[N - k] = { l.real() + r.imag(), r.real() - l.imag() };
                }
            }
            fft.run(z.data(), true);
            float * f = frame.data() + (size_t) t * N * 2;
            for (int i = 0; i < N; i++) {
                float w  = m->window[i] / (float) N;
                f[i]     = z[i].real() * w;
                f[N + i] = z[i].imag() * w;
            }
        }
    });
    // every output sample only touches the few frames around it, so ranges can run side by side
    bsr_parallel(SF_FRAMES - 1, [&](int h0, int h1) {
        const int          a = h0 * SF_HOP, b = h1 * SF_HOP;
        std::vector<float> env(b - a, 0.0f);
        for (int ch = 0; ch < SF_CH; ch++) {
            std::fill(out + (size_t) ch * SF_CHUNK + a, out + (size_t) ch * SF_CHUNK + b, 0.0f);
        }
        for (int t = (std::max)(0, (a - N / 2) / SF_HOP); t < SF_FRAMES && t * SF_HOP - N / 2 < b; t++) {
            const int     s = t * SF_HOP - N / 2, i0 = (std::max)(0, a - s), i1 = (std::min)(N, b - s);
            const float * f = frame.data() + (size_t) t * N * 2;
            for (int i = i0; i < i1; i++) {
                out[s + i] += f[i];
                out[SF_CHUNK + s + i] += f[N + i];
                env[s + i - a] += m->window[i] * m->window[i];
            }
        }
        for (int i = a; i < b; i++) {
            float e = env[i - a] > 1e-11f ? 1.0f / env[i - a] : 0.0f;
            out[i] *= e;
            out[SF_CHUNK + i] *= e;
        }
    });
}

// graphs

struct SFGraph {
    ggml_context * ctx;
    ggml_cgraph *  gf;
    bool           on_cpu;

    explicit SFGraph(const SFModel * m) : on_cpu(m->backend == m->cpu_backend) {
        ctx = ggml_init({ SF_MAX_NODES * ggml_tensor_overhead() + ggml_graph_overhead_custom(SF_MAX_NODES, false), NULL, true });
        gf  = ggml_new_graph_custom(ctx, SF_MAX_NODES, false);
    }

    ~SFGraph() { ggml_free(ctx); }

    void add(ggml_tensor * t) { ggml_build_forward_expand(gf, t); }

    ggml_tensor * input(ggml_type type, int64_t n0, int64_t n1 = 1, int64_t n2 = 1) {
        ggml_tensor * t = ggml_new_tensor_3d(ctx, type, n0, n1, n2);
        ggml_set_input(t);
        return t;
    }

    ggml_tensor * lin(const SFLin & l, ggml_tensor * x) {
        x = ggml_mul_mat(ctx, l.w, x);
        ggml_mul_mat_set_hint(x, GGML_HINT_F16_BULK);
        return l.b ? ggml_add(ctx, x, l.b) : x;
    }

    ggml_tensor * rms(ggml_tensor * x, ggml_tensor * g, float eps) { return ggml_mul(ctx, ggml_rms_norm(ctx, x, eps), g); }

    ggml_tensor * layer_norm(ggml_tensor * x, ggml_tensor * g, ggml_tensor * b) {
        return ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, x, 1e-5f), g), b);
    }

    // channels first [C, W, H] to the planes the 2d convs want and back
    ggml_tensor * to_planes(ggml_tensor * x) { return ggml_cont(ctx, ggml_permute(ctx, x, 2, 0, 1, 3)); }

    ggml_tensor * from_planes(ggml_tensor * x) { return ggml_cont(ctx, ggml_permute(ctx, x, 1, 2, 0, 3)); }

    ggml_tensor * conv(const SFLin & l, ggml_tensor * x) {
        x = ggml_conv_2d_direct(ctx, l.w, x, 1, 1, 1, 1, 1, 1);
        return ggml_add(ctx, x, ggml_reshape_3d(ctx, l.b, 1, 1, l.b->ne[0]));
    }

    // depthwise over the middle dim of [C, W, H], h slides over the last one instead
    ggml_tensor * depthwise(const SFLin & l, ggml_tensor * x, bool h = false, int stride = 1) {
        const int64_t C = x->ne[0], K = l.w->ne[1];
        ggml_tensor * k = ggml_reshape_4d(ctx, l.w, h ? 1 : K, h ? K : 1, 1, C);
        if (on_cpu) {
            // the weights are channels first already, ggml-cpu just checks that the strides say so
            k = ggml_permute(ctx, ggml_reshape_4d(ctx, ggml_cast(ctx, l.w, GGML_TYPE_F32), 1, C, h ? 1 : K, h ? K : 1), 2, 3, 0, 1);
        }
        ggml_tensor * p = h ? ggml_permute(ctx, x, 2, 0, 1, 3) : ggml_permute(ctx, ggml_reshape_4d(ctx, x, C, x->ne[1], 1, x->ne[2]), 2, 0, 1, 3);
        ggml_tensor * y = ggml_conv_2d_dw_direct(ctx, k, p, h ? 1 : stride, h ? stride : 1, h ? 0 : (int) K / 2, h ? (int) K / 2 : 0, 1, 1);
        y               = ggml_permute(ctx, y, 1, 2, 0, 3);
        y               = h ? ggml_view_3d(ctx, y, C, y->ne[1], y->ne[2], y->nb[1], y->nb[2], 0) :
                              ggml_view_3d(ctx, y, C, y->ne[1], y->ne[3], y->nb[1], y->nb[3], 0);
        return ggml_add(ctx, y, l.b);
    }
};

// audio encoder, then every separator's adapters into the state tensors
static bool sf_run_encoder(SFModel * m, const std::vector<float> & patches, int steps, int frames, const std::vector<bool> & use) {
    const SFConfig & c = m->cfg;
    SFGraph          g(m);
    ggml_context *   ctx = g.ctx;
    const int        W = c.enc_dim, H = c.enc_heads, D = W / H, N = steps * SF_PATCHES, L = c.enc_depth + 1;

    ggml_tensor * in    = g.input(GGML_TYPE_F32, SF_PATCH_T * SF_PATCH_F, N);
    ggml_tensor * p_t   = g.input(GGML_TYPE_I32, N);
    ggml_tensor * p_f   = g.input(GGML_TYPE_I32, N);
    ggml_tensor * f_t   = g.input(GGML_TYPE_F32, D / 4);
    ggml_tensor * f_f   = g.input(GGML_TYPE_F32, D / 4);
    ggml_tensor * left  = g.input(GGML_TYPE_I32, frames);
    ggml_tensor * right = g.input(GGML_TYPE_I32, frames);
    ggml_tensor * frac  = g.input(GGML_TYPE_F32, 1, frames);

    // the separator's big buffer is free while the encoder runs
    ggml_tensor * feats = ggml_view_3d(ctx, m->x, SF_FEAT, L, steps, SF_FEAT * sizeof(float), (size_t) SF_FEAT * L * sizeof(float), 0);
    auto          pool  = [&](int i, ggml_tensor * x) {
        // 128 channel averages per patch, the 8 patches of a step side by side
        x = ggml_reshape_3d(ctx, x, W / 128, 128, N);
        x = ggml_reshape_2d(ctx, ggml_mean(ctx, x), SF_FEAT, steps);
        g.add(ggml_cpy(ctx, x, ggml_view_2d(ctx, feats, SF_FEAT, steps, feats->nb[2], (size_t) i * feats->nb[1])));
    };

    ggml_tensor * x = ggml_add(ctx, ggml_mul_mat(ctx, m->patch, in), m->patch_b);
    x               = g.layer_norm(x, m->patch_norm, m->patch_norm_b);
    pool(0, x);
    // the reference turns over -1..1, only the differences between tokens matter so whole steps do the same
    auto rope = [&](ggml_tensor * t) {
        auto half = [&](int i, ggml_tensor * pos, ggml_tensor * f) {
            ggml_tensor * v = ggml_view_3d(ctx, t, D / 2, H, N, t->nb[1], t->nb[2], (size_t) i * (D / 2) * t->nb[0]);
            return ggml_rope_ext(ctx, v, pos, f, D / 2, 0, 0, 1.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        };
        t = ggml_concat(ctx, half(0, p_t, f_t), half(1, p_f, f_f), 0);
        return ggml_permute(ctx, t, 0, 2, 1, 3);
    };
    for (int i = 0; i < c.enc_depth; i++) {
        const SFEncBlock & b   = m->enc[i];
        ggml_tensor *      qkv = g.lin(b.qkv, g.layer_norm(x, b.an, b.an_b));
        auto               part = [&](int j) {
            return ggml_view_3d(ctx, qkv, D, H, N, (size_t) D * qkv->nb[0], qkv->nb[1], (size_t) j * W * qkv->nb[0]);
        };
        ggml_tensor * q = rope(part(0));
        ggml_tensor * k = ggml_cast(ctx, rope(part(1)), GGML_TYPE_F16);
        ggml_tensor * v = ggml_cast(ctx, ggml_permute(ctx, part(2), 0, 2, 1, 3), GGML_TYPE_F16);
        ggml_tensor * a = ggml_flash_attn_ext(ctx, q, k, v, NULL, 1.0f / sqrtf((float) D), 0.0f, 0.0f);
        ggml_prec_set_acc(a, GGML_PREC_F32);
        x = ggml_add(ctx, x, g.lin(b.out, ggml_reshape_2d(ctx, a, W, N)));
        x = ggml_add(ctx, x, g.lin(b.down, ggml_swiglu(ctx, g.lin(b.up, g.layer_norm(x, b.fn, b.fn_b)))));
        if (i + 1 < c.enc_depth) {
            pool(i + 1, x);
        }
    }
    pool(c.enc_depth, g.layer_norm(x, m->enc_norm, m->enc_norm_b));

    // encoder steps to separator frames, then each layer's features normalized
    ggml_tensor * flat = ggml_reshape_2d(ctx, feats, (int64_t) SF_FEAT * L, steps);
    ggml_tensor * fl   = ggml_get_rows(ctx, flat, left);
    ggml_tensor * fr   = ggml_get_rows(ctx, flat, right);
    ggml_tensor * f    = ggml_add(ctx, fl, ggml_mul(ctx, ggml_sub(ctx, fr, fl), frac));
    f                  = ggml_norm(ctx, ggml_reshape_3d(ctx, f, SF_FEAT, L, frames), 1e-5f);
    f                  = ggml_cont(ctx, ggml_permute(ctx, f, 2, 0, 1, 3));
    for (size_t n = 0; n < m->seps.size(); n++) {
        if (!use[n]) {
            continue;
        }
        const SFSeparator & s = m->seps[n];
        // [adapters, frames, channels]
        ggml_tensor * mix = ggml_mul_mat(ctx, s.mix, f);
        for (int i = 0; i <= c.depth; i++) {
            const SFAdapter & a = s.ad[i];
            const int         stride = i ? c.strides[i - 1] : 1, T = (frames + stride - 1) / stride;
            ggml_tensor *     y = ggml_view_3d(ctx, mix, 1, T, SF_FEAT, mix->nb[1] * stride, mix->nb[2], (size_t) i * mix->nb[0]);
            y                   = ggml_cont(ctx, ggml_permute(ctx, y, 2, 1, 0, 3));
            y                   = g.lin(a.in, ggml_add(ctx, ggml_reshape_2d(ctx, y, SF_FEAT, T), a.mix_b));
            y                   = g.lin(a.out, ggml_gelu_erf(ctx, y));
            y                   = g.depthwise(a.dw, ggml_reshape_3d(ctx, y, c.dim, T, 1));
            g.add(ggml_cpy(ctx, y, ggml_view_3d(ctx, s.res[i], c.dim, T, 1, s.res[i]->nb[2], s.res[i]->nb[3], 0)));
        }
    }

    if (!ggml_backend_sched_alloc_graph(m->sched, g.gf)) {
        fprintf(stderr, "[SF] FATAL: failed to allocate the encoder graph\n");
        return false;
    }
    std::vector<int32_t> pos(N), lo(frames), hi(frames);
    std::vector<float>   fq(D / 4), fr_v(frames);
    ggml_backend_tensor_set(in, patches.data(), 0, ggml_nbytes(in));
    for (int axis = 0; axis < 2; axis++) {
        const int n = axis ? SF_PATCHES : steps;
        for (int i = 0; i < N; i++) {
            pos[i] = axis ? i % SF_PATCHES : i / SF_PATCHES;
        }
        for (int i = 0; i < D / 4; i++) {
            double turn = M_PI * pow(2.0, log2(112.0) * i / (D / 4 - 1));
            fq[i]       = (float) (n > 1 ? (n - 1) / (2.0 * turn) : 1.0);
        }
        ggml_backend_tensor_set(axis ? p_f : p_t, pos.data(), 0, (size_t) N * sizeof(int32_t));
        ggml_backend_tensor_set(axis ? f_f : f_t, fq.data(), 0, fq.size() * sizeof(float));
    }
    for (int i = 0; i < frames; i++) {
        const double hop = SF_PATCH_T * SF_ENC_HOP;
        double       p   = ((double) i * SF_HOP / SF_RATE * SF_ENC_RATE - (hop - 1) / 2.0) / hop;
        p                = (std::min)((std::max)(p, 0.0), (double) (steps - 1));
        lo[i]            = (int) p;
        hi[i]            = (std::min)(lo[i] + 1, steps - 1);
        fr_v[i]          = (float) (p - lo[i]);
    }
    ggml_backend_tensor_set(left, lo.data(), 0, lo.size() * sizeof(int32_t));
    ggml_backend_tensor_set(right, hi.data(), 0, hi.size() * sizeof(int32_t));
    ggml_backend_tensor_set(frac, fr_v.data(), 0, fr_v.size() * sizeof(float));
    bool ok = ggml_backend_sched_graph_compute(m->sched, g.gf) == GGML_STATUS_SUCCESS;
    ggml_backend_sched_reset(m->sched);
    return ok;
}

// one time or band block over S * B rows, x is updated in place
static ggml_tensor * sf_block(SFGraph & g, const SFConfig & c, const SFBlock & b, ggml_tensor * x, ggml_tensor * pos, ggml_tensor * turn, int S, int B) {
    ggml_context * ctx = g.ctx;
    const int      D = SF_HEAD, H = c.heads, inner = D * H;
    const int64_t  N = (int64_t) S * B;

    auto conv = [&](ggml_tensor * x) {
        ggml_tensor * h = g.lin(b.cp1, g.rms(x, b.cn1, 1e-24f));
        ggml_tensor * l = ggml_view_2d(ctx, h, c.dim, N, h->nb[1], 0);
        ggml_tensor * r = ggml_view_2d(ctx, h, c.dim, N, h->nb[1], (size_t) c.dim * h->nb[0]);
        h               = ggml_mul(ctx, ggml_cont(ctx, l), ggml_sigmoid(ctx, ggml_cont(ctx, r)));
        h               = g.depthwise(b.dw, ggml_reshape_3d(ctx, h, c.dim, S, B));
        h               = ggml_silu(ctx, g.rms(ggml_reshape_2d(ctx, h, c.dim, N), b.cn2, 1e-24f));
        return ggml_add_inplace(ctx, x, g.lin(b.cp2, h));
    };
    if (b.pack) {
        auto op = [&](int parts) { return ggml_axial_block(ctx, x, b.pack, turn, b.bias, H, S, B, 1, S, parts); };
        if (!b.cp1.w) {
            return op(GGML_AXIAL_ATTN | GGML_AXIAL_FF);
        }
        x = op(GGML_AXIAL_ATTN);
        x = conv(x);
        return op(GGML_AXIAL_FF);
    }

    ggml_tensor * xn = g.rms(x, b.an, 1e-24f);
    ggml_tensor * w  = b.qkv.w;
    ggml_tensor * qw = ggml_mul_mat(ctx, ggml_view_2d(ctx, w, c.dim, inner, w->nb[1], 0), xn);
    ggml_tensor * kv = ggml_mul_mat(ctx, ggml_view_2d(ctx, w, c.dim, 2 * inner, w->nb[1], inner * w->nb[1]), xn);
    kv               = ggml_cast(ctx, kv, GGML_TYPE_F16);
    // built in this order so the backend can fold everything after the attention into one step
    ggml_tensor * gate = ggml_sigmoid(ctx, g.lin(b.gate, xn));
    g.add(qw);
    g.add(kv);
    g.add(gate);
    auto head = [&](ggml_tensor * src, int i) {
        return ggml_view_4d(ctx, src, D, H, S, B, (size_t) D * src->nb[0], src->nb[1], src->nb[1] * S, (size_t) i * inner * src->nb[0]);
    };
    auto rope = [&](ggml_tensor * t) {
        t = ggml_rope_ext(ctx, t, pos, NULL, D, 0, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        return ggml_permute(ctx, t, 0, 2, 1, 3);
    };
    ggml_tensor * v = head(kv, 1);
    ggml_tensor * a = ggml_flash_attn_ext(ctx, rope(head(qw, 0)), rope(head(kv, 0)), ggml_permute(ctx, v, 0, 2, 1, 3), b.bias,
                                          1.0f / sqrtf((float) D), 0.0f, 0.0f);
    ggml_prec_set_acc(a, GGML_PREC_F32);
    if (b.gain) {
        a = ggml_add(ctx, a, ggml_mul(ctx, ggml_cast(ctx, v, GGML_TYPE_F32), ggml_reshape_2d(ctx, b.gain, 1, H)));
    }
    a = ggml_mul(ctx, a, ggml_reshape_4d(ctx, gate, 1, H, S, B));
    x                  = ggml_add_inplace(ctx, x, g.lin(b.out, ggml_reshape_2d(ctx, a, inner, N)));

    if (b.cp1.w) {
        x = conv(x);
    }
    ggml_tensor * h = ggml_gelu_erf(ctx, g.lin(b.up, g.rms(x, b.fn, 1e-24f)));
    x               = ggml_add_inplace(ctx, x, g.lin(b.down, h));
    return ggml_mul_inplace(ctx, ggml_rms_norm_inplace(ctx, x, 1e-24f), b.norm);
}

// learned queries over the frequency axis, x is [dim, keys, T]
static ggml_tensor * sf_spectral(SFGraph & g, const SFConfig & c, const SFSpectral & e, ggml_tensor * x) {
    ggml_context * ctx = g.ctx;
    const int      H = c.sheads, D = c.sdim / H, K = (int) x->ne[1], T = (int) x->ne[2], Q = (int) e.query->ne[1];

    x                = ggml_reshape_2d(ctx, x, c.sdim, (int64_t) K * T);
    ggml_tensor * kv = ggml_cast(ctx, ggml_mul_mat(ctx, e.kv.w, g.rms(x, e.norm, 1e-6f)), GGML_TYPE_F16);
    auto          part = [&](int i) {
        ggml_tensor * t = ggml_view_4d(ctx, kv, D, H, K, T, (size_t) 2 * D * kv->nb[0], kv->nb[1], kv->nb[1] * K, (size_t) i * D * kv->nb[0]);
        return ggml_permute(ctx, t, 0, 2, 1, 3);
    };
    ggml_tensor * q = ggml_repeat_4d(ctx, e.query, D, Q, H, T);
    ggml_tensor * a = ggml_flash_attn_ext(ctx, q, part(0), part(1), e.bias, 1.0f / sqrtf((float) D), 0.0f, 0.0f);
    ggml_prec_set_acc(a, GGML_PREC_F32);
    x = ggml_mul_mat(ctx, e.proj.w, ggml_reshape_2d(ctx, a, c.sdim, (int64_t) Q * T));
    // value first, gate second
    ggml_tensor * h = ggml_swiglu_swapped(ctx, g.lin(e.up, g.rms(x, e.ff_norm, 1e-6f)));
    x               = ggml_add(ctx, x, g.lin(e.down, h));
    return ggml_reshape_3d(ctx, x, c.sdim, Q, T);
}

#define SF_SLAB_ROWS 52000

// frames of spectrogram handled at once, keeps the full resolution ends out of gigabytes
#define SF_SLAB_T 96

struct SFMaskSlab {
    ggml_tensor * t;
    int           t0, n;
};

// spectra [plane][frame][bin] of the inputs to masks in raw, laid out [slab][plane][frame][bin]
static bool sf_run_separator(SFModel * m, const SFSeparator & s, const float * spec, int pass, int feat_frames, BSRHostBuf & raw) {
    const SFConfig & c = m->cfg;
    SFGraph          g(m);
    ggml_context *   ctx = g.ctx;
    const int        T = SF_FRAMES, F = SF_BINS, B = c.bands, dim = c.dim, planes = 2 * SF_CH * m->inputs;

    ggml_tensor * in  = g.input(GGML_TYPE_F32, F, T, planes);
    ggml_tensor * pos = g.input(GGML_TYPE_I32, (std::max)(T, B));
    auto          pos_n = [&](int n) { return ggml_view_1d(ctx, pos, n, 0); };

    // a 3x3 conv over [t0, t1) reads a frame more on both sides unless the song chunk ends there
    auto margins = [&](int t0, int t1, int & a, int & b) {
        a = (std::max)(0, t0 - 1);
        b = (std::min)(T, t1 + 1);
    };
    auto crop = [&](ggml_tensor * y, int skip, int n) {
        return ggml_view_3d(ctx, y, y->ne[0], n, y->ne[2], y->nb[1], y->nb[2], (size_t) skip * y->nb[1]);
    };

    ggml_tensor * x    = m->x;
    ggml_tensor * bins = ggml_view_3d(ctx, x, c.sdim, B, T, c.sdim * sizeof(float), (size_t) c.sdim * B * sizeof(float), 0);
    for (int t0 = 0; t0 < T; t0 += SF_SLAB_T) {
        int t1 = (std::min)(T, t0 + SF_SLAB_T), a, b;
        margins(t0, t1, a, b);
        ggml_tensor * y = ggml_cont(ctx, ggml_view_3d(ctx, in, F, b - a, planes, in->nb[1], in->nb[2], (size_t) a * in->nb[1]));
        y               = crop(g.conv(s.enc.in, y), t0 - a, t1 - t0);
        y               = sf_spectral(g, c, s.enc, g.rms(g.from_planes(y), s.enc.in_norm, 1e-6f));
        g.add(ggml_cpy(ctx, y, ggml_view_3d(ctx, bins, c.sdim, B, t1 - t0, bins->nb[1], bins->nb[2], (size_t) t0 * bins->nb[2])));
    }
    {
        ggml_tensor * y = g.rms(g.from_planes(g.conv(s.enc.out, g.to_planes(bins))), s.enc.out_norm, 1e-6f);
        if (s.pass) {
            int row = (std::min)(pass, (int) s.pass->ne[1] - 1);
            y       = ggml_add(ctx, y, ggml_view_1d(ctx, s.pass, dim, (size_t) row * s.pass->nb[1]));
        }
        g.add(ggml_cpy(ctx, y, x));
    }
    auto condition = [&](ggml_tensor * x, int i) {
        int           stride = i ? c.strides[i - 1] : 1, n = (feat_frames + stride - 1) / stride;
        ggml_tensor * r = ggml_view_3d(ctx, s.res[i], dim, 1, n, s.res[i]->nb[1], s.res[i]->nb[2], 0);
        g.add(ggml_add_inplace(ctx, ggml_view_3d(ctx, x, dim, B, n, x->nb[1], x->nb[2], 0), r));
    };
    condition(x, 0);

    std::vector<ggml_tensor *> skips;
    int                        stride = 1;
    for (int i = 0; i < c.depth; i++) {
        if (c.strides[i] > stride) {
            const SFScale & sc = s.scale[skips.size()];
            skips.push_back(x);
            ggml_tensor * y = g.depthwise(sc.dw, x, true, 2);
            y               = ggml_reshape_2d(ctx, y, dim, y->ne[1] * y->ne[2]);
            y               = ggml_silu(ctx, g.rms(g.lin(sc.proj, y), sc.norm, 1e-24f));
            x               = ggml_reshape_3d(ctx, y, dim, B, y->ne[1] / B);
            g.add(x);
        } else if (c.strides[i] < stride) {
            ggml_tensor * skip = skips.back();
            skips.pop_back();
            const SFScale & sc = s.scale[skips.size()];
            const int64_t   n = x->ne[2], row = (int64_t) dim * B;
            // in between frames are the average of their neighbors
            ggml_tensor * f    = ggml_reshape_3d(ctx, x, row, 1, n);
            ggml_tensor * next = ggml_concat(ctx, ggml_view_3d(ctx, f, row, 1, n - 1, f->nb[1], f->nb[2], f->nb[2]),
                                             ggml_view_3d(ctx, f, row, 1, 1, f->nb[1], f->nb[2], (size_t) (n - 1) * f->nb[2]), 2);
            f                  = ggml_concat(ctx, f, ggml_scale(ctx, ggml_add(ctx, f, next), 0.5f), 1);
            f                  = ggml_reshape_3d(ctx, f, dim, B, 2 * n);
            f                  = ggml_cont(ctx, ggml_view_3d(ctx, f, dim, B, skip->ne[2], f->nb[1], f->nb[2], 0));
            x                  = ggml_add(ctx, f, g.lin(sc.up, skip));
            g.add(x);
        }
        stride          = c.strides[i];
        const int Ts    = (int) x->ne[2];
        const int bstep = (std::max)(1, (std::min)(B, SF_SLAB_ROWS / Ts)), tstep = (std::max)(1, (std::min)(Ts, SF_SLAB_ROWS / B));
        if (s.time[i].pack && !s.time[i].cp1.w) {
            // reads and writes the rows where they are, no turning around
            g.add(ggml_axial_block(ctx, x, s.time[i].pack, m->turn, s.time[i].bias, c.heads, Ts, B, B, 1, GGML_AXIAL_ATTN | GGML_AXIAL_FF));
            g.add(ggml_axial_block(ctx, x, s.band[i].pack, m->turn, s.band[i].bias, c.heads, B, Ts, 1, B, GGML_AXIAL_ATTN | GGML_AXIAL_FF));
            condition(x, i + 1);
            continue;
        }
        for (int b0 = 0; b0 < B; b0 += bstep) {
            const int     n  = (std::min)(bstep, B - b0);
            ggml_tensor * xs = ggml_view_3d(ctx, x, dim, n, Ts, x->nb[1], x->nb[2], (size_t) b0 * x->nb[1]);
            ggml_tensor * y  = ggml_cont(ctx, ggml_permute(ctx, xs, 0, 2, 1, 3));
            y                = sf_block(g, c, s.time[i], ggml_reshape_2d(ctx, y, dim, (int64_t) Ts * n), pos_n(Ts), m->turn, Ts, n);
            g.add(ggml_cpy(ctx, ggml_permute(ctx, ggml_reshape_3d(ctx, y, dim, Ts, n), 0, 2, 1, 3), xs));
        }
        for (int t0 = 0; t0 < Ts; t0 += tstep) {
            const int     n  = (std::min)(tstep, Ts - t0);
            ggml_tensor * xs = ggml_view_2d(ctx, x, dim, (int64_t) B * n, x->nb[1], (size_t) t0 * x->nb[2]);
            g.add(sf_block(g, c, s.band[i], xs, pos_n(B), m->turn, B, n));
        }
        condition(x, i + 1);
    }

    ggml_tensor * low = g.from_planes(g.conv(s.dec.in, g.to_planes(x)));
    g.add(low);
    std::vector<SFMaskSlab> slabs;
    for (int t0 = 0; t0 < T; t0 += SF_SLAB_T) {
        int t1 = (std::min)(T, t0 + SF_SLAB_T), a, b;
        margins(t0, t1, a, b);
        ggml_tensor * y = ggml_view_3d(ctx, low, c.sdim, B, b - a, low->nb[1], low->nb[2], (size_t) a * low->nb[2]);
        y               = g.conv(s.dec.out, g.to_planes(sf_spectral(g, c, s.dec, y)));
        y               = ggml_cont(ctx, crop(y, t0 - a, t1 - t0));
        ggml_set_output(y);
        g.add(y);
        slabs.push_back({ y, t0, t1 - t0 });
    }

    if (!ggml_backend_sched_alloc_graph(m->sched, g.gf)) {
        fprintf(stderr, "[SF] FATAL: failed to allocate the separator graph\n");
        return false;
    }
    ggml_backend_tensor_set(in, spec, 0, ggml_nbytes(in));
    // nothing reads it when the blocks run as one op
    if (pos->buffer) {
        std::vector<int32_t> p(pos->ne[0]);
        for (size_t i = 0; i < p.size(); i++) {
            p[i] = (int32_t) i;
        }
        ggml_backend_tensor_set(pos, p.data(), 0, p.size() * sizeof(int32_t));
    }
    bool    ok  = ggml_backend_sched_graph_compute(m->sched, g.gf) == GGML_STATUS_SUCCESS;
    float * dst = raw.get(m->backend, (size_t) T * F * m->masks);
    for (const SFMaskSlab & k : slabs) {
        ggml_backend_tensor_get(k.t, dst + (size_t) k.t0 * F * m->masks, 0, ggml_nbytes(k.t));
    }
    ggml_backend_sched_reset(m->sched);
    return ok;
}

// row of bins for one frame of one mask plane in what sf_run_separator downloaded
static const float * sf_mask_row(const SFModel * m, const float * raw, int t, int plane) {
    const int k = t / SF_SLAB_T * SF_SLAB_T, n = (std::min)(SF_SLAB_T, SF_FRAMES - k);
    return raw + (size_t) k * SF_BINS * m->masks + ((size_t) plane * n + (t - k)) * SF_BINS;
}

// chunks

struct SFChunk {
    int                start, len, steps;
    bool               loud;
    std::vector<float> wave, patches, spec;
};

struct SFEstimate {
    std::vector<float> spec, wave;
    std::future<void>  post;
};

// full track at 44.1k: mix planar [2][L], out[stem] planar [2][L], only stems named in want are made
static bool sf_separate_stems(SFModel * m, const float * mix, int L, int overlap, int passes, const std::vector<bool> & want,
                              std::vector<std::vector<float>> & out, bool (*cancel)(void *) = nullptr, void * cancel_data = nullptr,
                              const char * label = "", const SepReady & ready = {}) {
    const SFConfig & c = m->cfg;
    const int        C = SF_CHUNK, NS = (int) c.stems.size(), n_seps = (int) m->seps.size();
    // 1 only overlaps the fades, close to half the work of 2
    const int        ov = overlap > 0 ? overlap : c.num_overlap, fade = C / 10, hop = ov > 1 ? C / ov : C - fade, margin = C - hop;
    const int        pad = c.extend && L > 2 * margin ? margin : 0, Lp = L + 2 * pad;
    const int        P = c.passes ? (std::max)(1, (std::min)(passes > 0 ? passes : 1, 4)) : 1;

    std::vector<bool> use(n_seps);
    for (int n = 0; n < n_seps; n++) {
        for (int i = 0; i < m->seps[n].n_stems; i++) {
            use[n] = use[n] || want[m->seps[n].stem0 + i];
        }
    }
    std::vector<int> starts;
    if (c.extend) {
        for (int s = 0; s < pad + L; s += hop) {
            starts.push_back(s);
        }
    } else {
        const int last = (std::max)(0, L - C);
        for (int s = 0; s < last; s += hop) {
            starts.push_back(s);
        }
        starts.push_back(last);
    }
    auto sample = [&](int ch, int i) {
        i -= pad;
        i = i < 0 ? -i : i >= L ? 2 * (L - 1) - i : i;
        return mix[(size_t) ch * L + (std::min)((std::max)(i, 0), L - 1)];
    };

    BSRFFT fft, fft_enc;
    fft.init(SF_NFFT);
    fft_enc.init(SF_ENC_NFFT);
    std::vector<std::vector<float>> result(NS);
    for (int s = 0; s < NS; s++) {
        if (want[s]) {
            result[s].assign((size_t) SF_CH * Lp, 0.0f);
        }
    }
    std::vector<float> weight(Lp, 0.0f);
    const int          total = (int) starts.size();
    const size_t       plane = (size_t) SF_FRAMES * SF_BINS;

    auto prepare = [&](int n) {
        SFChunk k;
        k.start = starts[n];
        k.len   = (std::min)(C, Lp - k.start);
        k.wave.resize((size_t) SF_CH * C);
        const bool refl = c.extend && k.len > C / 2;
        float      peak = 0.0f;
        for (int ch = 0; ch < SF_CH; ch++) {
            float * d = k.wave.data() + (size_t) ch * C;
            for (int i = 0; i < k.len; i++) {
                d[i] = sample(ch, k.start + i);
                peak = (std::max)(peak, fabsf(d[i]));
            }
            for (int i = k.len; i < C; i++) {
                d[i] = refl ? d[2 * (k.len - 1) - i] : 0.0f;
            }
        }
        k.loud = peak >= BSR_QUIET;
        if (k.loud) {
            k.steps = sf_patches(m, fft_enc, k.wave.data(), C, k.len, k.patches);
            k.spec.resize(4 * plane * m->inputs);
            sf_stft(m, fft, k.wave.data(), 1.0f / m->inputs, k.spec.data());
            for (int i = 1; i < m->inputs; i++) {
                memcpy(k.spec.data() + 4 * plane * i, k.spec.data(), 4 * plane * sizeof(float));
            }
        }
        return k;
    };
    auto window = [&](const SFChunk & k, int i) {
        float w = 1.0f;
        if (k.start > 0 && i < fade) {
            w = (float) i / (float) (fade - 1);
        }
        if (k.start + k.len < Lp && i >= k.len - fade) {
            w = 1.0f - (float) (i - (k.len - fade)) / (float) (fade - 1);
        }
        return w;
    };
    auto deposit = [&](const SFChunk & k, int stem, const float * wave) {
        for (int ch = 0; ch < SF_CH; ch++) {
            const float * src = wave + (size_t) ch * C;
            float *       dst = result[stem].data() + (size_t) ch * Lp + k.start;
            for (int i = 0; i < k.len; i++) {
                dst[i] += src[i] * window(k, i);
            }
        }
    };

    Timer                   t_all;
    double                  enc_ms = 0.0, sep_ms = 0.0;
    std::vector<SFEstimate> est(n_seps);
    std::future<SFChunk>    next = std::async(std::launch::async, prepare, 0);
    SFChunk                 cur, prev;
    int                     n_raw = 0;
    std::future<void>       posts[4];
    bool                    ok = true;
    auto                    settle = [&]() {
        for (auto & p : posts) {
            if (p.valid()) {
                p.get();
            }
        }
    };
    const SepPeek peek = [&](int s, int from, int n, float * dst) {
        for (int ch = 0; ch < SF_CH; ch++) {
            const float * src = result[s].data() + (size_t) ch * Lp + pad + from;
            for (int i = 0; i < n; i++) {
                float w                  = weight[pad + from + i];
                dst[(size_t) ch * n + i] = w > 0.0f ? src[i] / w : 0.0f;
            }
        }
    };
    std::future<void> feed;
    auto              tell = [&](int upto) {
        if (feed.valid()) {
            feed.get();
        }
        upto = (std::max)(0, (std::min)(upto, L));
        if (ready && upto > 0) {
            feed = std::async(std::launch::async, [&, upto]() { ready(upto, peek); });
        }
    };
    for (int n = 0; ok && n < total; n++) {
        if (cancel && cancel(cancel_data)) {
            ok = false;
            break;
        }
        SFChunk   fresh = next.get();
        const int begin = fresh.start - pad;
        if (n + 1 < total) {
            next = std::async(std::launch::async, prepare, n + 1);
        }
        for (int i = 0; i < fresh.len; i++) {
            weight[fresh.start + i] += window(fresh, i);
        }
        if (fresh.loud) {
            Timer     t;
            const int frames = (fresh.len + SF_HOP - 1) / SF_HOP;
            ok               = sf_run_encoder(m, fresh.patches, fresh.steps, frames, use);
            enc_ms += t.ms();
            // the cpu still turns the last chunk's masks into sound while the gpu listens to this one
            settle();
            tell(begin);
            cur = std::move(fresh);
            for (int p = 0; ok && p < P; p++) {
                for (int s = 0; ok && s < n_seps; s++) {
                    if (!use[s]) {
                        continue;
                    }
                    SFEstimate & e = est[s];
                    if (e.post.valid()) {
                        e.post.get();
                    }
                    const int slot = n_raw++ % 4;
                    if (posts[slot].valid()) {
                        posts[slot].get();
                    }
                    Timer t2;
                    ok = sf_run_separator(m, m->seps[s], p ? e.spec.data() : cur.spec.data(), p, frames, m->raw[slot]);
                    sep_ms += t2.ms();
                    auto post = [&, s, p, slot]() {
                        SFEstimate &        q    = est[s];
                        const float *       sp   = p ? q.spec.data() : cur.spec.data();
                        const float *       raw  = m->raw[slot].get(m->backend, 0);
                        const SFSeparator & sep  = m->seps[s];
                        std::vector<float>  wave((size_t) m->outputs * SF_CH * C);
                        auto                row = [&](int t, int pl) { return sf_mask_row(m, raw, t, pl); };
                        for (int o = 0; o < m->outputs; o++) {
                            if (c.passes || want[sep.stem0 + o]) {
                                sf_istft(m, fft, sp, row, o, wave.data() + (size_t) o * SF_CH * C);
                            }
                        }
                        if (c.passes) {
                            // whatever the estimates miss of the mixture is shared between them
                            for (size_t i = 0; i < (size_t) SF_CH * C; i++) {
                                float left = cur.wave[i];
                                for (int o = 0; o < m->outputs; o++) {
                                    left -= wave[(size_t) o * SF_CH * C + i];
                                }
                                left /= (float) m->outputs;
                                for (int o = 0; o < m->outputs; o++) {
                                    wave[(size_t) o * SF_CH * C + i] += left;
                                }
                            }
                        }
                        if (p + 1 < P) {
                            q.spec.resize(4 * plane * m->inputs);
                            for (int o = 0; o < m->outputs; o++) {
                                sf_stft(m, fft, wave.data() + (size_t) o * SF_CH * C, 1.0f, q.spec.data() + 4 * plane * o);
                            }
                            return;
                        }
                        for (int o = 0; o < sep.n_stems; o++) {
                            if (want[sep.stem0 + o]) {
                                deposit(cur, sep.stem0 + o, wave.data() + (size_t) o * SF_CH * C);
                            }
                        }
                    };
                    auto fut = std::async(std::launch::async, post);
                    if (p + 1 < P) {
                        e.post = std::move(fut);
                    } else {
                        posts[slot] = std::move(fut);
                    }
                }
            }
        } else {
            settle();
            tell(begin);
        }
        ace_progress("separate", n + 1, total, label);
    }
    for (auto & e : est) {
        if (e.post.valid()) {
            e.post.get();
        }
    }
    settle();
    if (next.valid()) {
        next.get();
    }
    if (ok) {
        tell(L);
    }
    if (feed.valid()) {
        feed.get();
    }
    if (!ok) {
        return false;
    }
    fprintf(stderr, "[SF] %s: %d chunks, %.1fs of audio in %.2fs (encoder %.2fs, separator %.2fs)\n", c.name.c_str(), total,
            (double) L / SF_RATE, t_all.ms() / 1000.0, enc_ms / 1000.0, sep_ms / 1000.0);

    out.assign(NS, {});
    for (int s = 0; s < NS; s++) {
        if (!want[s]) {
            continue;
        }
        out[s].resize((size_t) SF_CH * L);
        for (int ch = 0; ch < SF_CH; ch++) {
            const float * src = result[s].data() + (size_t) ch * Lp + pad;
            for (int i = 0; i < L; i++) {
                float w                 = weight[pad + i];
                out[s][(size_t) ch * L + i] = w > 0.0f ? src[i] / w : 0.0f;
            }
        }
        std::vector<float>().swap(result[s]);
    }
    for (auto & r : m->raw) {
        r.release();
    }
    return true;
}
