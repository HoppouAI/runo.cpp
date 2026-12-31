#pragma once
// vr-net.h: uvr's vr 5.1 network (de-echo and friends) from a vr_cascaded gguf, the spectrogram side is in vr-spec.h

#include "../hsvc/fast-dot.h"
#include "bs-roformer.h"
#include "vr-spec.h"

#include <array>
#include <memory>

#define VR_WINDOW 512
#define VR_OFFSET 64  // frames on each side of a window that only give it context
#define VR_BATCH  1

struct VRLstm {
    ggml_tensor *      in[2];  // input weights run on the gpu
    ggml_tensor *      in_b[2];
    std::vector<float> rec[2], rec_b[2];
    int                hidden = 0;
};

struct VRConv {
    ggml_tensor *w, *b;
};

struct VRBase {
    VRConv enc1, enc[4][2], aspp[5], bottleneck, dec4, dec3, dec2, dec1, squeeze, dense;
    VRLstm lstm;
};

struct VRModel {
    VRSpec      spec;
    std::string name, residual;
    std::vector<std::string> stems;

    // low and high half of stage 1, the same for stage 2, then the full band
    VRBase        net[5];
    VRConv        narrow[2];
    ggml_tensor * out = nullptr;

    WeightCtx            wctx{};
    ggml_backend_t       backend     = nullptr;
    ggml_backend_t       cpu_backend = nullptr;
    ggml_backend_sched_t sched       = nullptr;
    BSRHostBuf           mask;
};

static bool vr_is_file(const char * path) {
    struct gguf_init_params params = { true, nullptr };
    struct gguf_context *   g      = gguf_init_from_file(path, params);
    if (!g) {
        return false;
    }
    int64_t k  = gguf_find_key(g, "general.architecture");
    bool    ok = k >= 0 && !strcmp(gguf_get_val_str(g, k), "vr_cascaded");
    gguf_free(g);
    return ok;
}

static bool vr_load(VRModel * m, const char * path) {
    GGUFModel gf;
    if (!gf_load(&gf, path)) {
        return false;
    }
    auto fail = [&](const char * why) {
        fprintf(stderr, "[VR] FATAL: %s: %s\n", path, why);
        gf_close(&gf);
        return false;
    };
    const int64_t ks = gguf_find_key(gf.gguf, "stems.sources");
    if (strcmp(gf_get_str(gf, "general.architecture"), "vr_cascaded") != 0 || ks < 0 || gguf_get_arr_n(gf.gguf, ks) != 2) {
        return fail("not a vr network");
    }
    m->name     = gf_get_str(gf, "general.name");
    m->stems    = { gguf_get_arr_str(gf.gguf, ks, 0) };
    m->residual = gguf_get_arr_str(gf.gguf, ks, 1);

    auto num = [&](const std::string & key) {
        const int64_t k = gguf_find_key(gf.gguf, key.c_str());
        if (k < 0) {
            return -1;
        }
        return gguf_get_kv_type(gf.gguf, k) == GGUF_TYPE_INT32 ? (int) gguf_get_val_i32(gf.gguf, k) : (int) gguf_get_val_u32(gf.gguf, k);
    };
    std::vector<VRBand> bands(4);
    if (num("vr.band_count") != 4) {
        return fail("only the 4 band layout is supported");
    }
    for (int d = 0; d < 4; d++) {
        const std::string p = "vr.band." + std::to_string(d) + ".";
        bands[d]            = { num(p + "sr"),        num(p + "hl"),       num(p + "n_fft"),     num(p + "crop_start"), num(p + "crop_stop"),
                                num(p + "hpf_start"), num(p + "hpf_stop"), num(p + "lpf_start"), num(p + "lpf_stop") };
    }
    auto taps = [&](const char * name) {
        std::vector<float> t;
        const ggml_tensor * x = ggml_get_tensor(gf.meta, name);
        if (x && x->type == GGML_TYPE_F32) {
            const float * p = (const float *) gf_get_data(gf, name);
            t.assign(p, p + ggml_nelements(x));
        }
        return t;
    };
    if (!m->spec.init(bands, num("vr.bins"), num("vr.pre_filter_start"), num("vr.pre_filter_stop"), taps("resample.44100.14700"),
                      taps("resample.14700.7350"), taps("resample.14700.44100"), taps("resample.7350.14700"))) {
        return fail("unexpected band layout");
    }

    BackendPair bp = backend_init("VR");
    m->backend     = bp.backend;
    m->cpu_backend = bp.cpu_backend;
    m->sched       = backend_sched_new(bp, 4096);
    wctx_init(&m->wctx, (int) gguf_get_n_tensors(gf.gguf) + 8);

    // the convolution runs in f16, storing it that way saves a cast on every call
    auto kernel = [&](const std::string & n) {
        ggml_tensor * src = ggml_get_tensor(gf.meta, n.c_str());
        if (!src || src->type != GGML_TYPE_F32) {
            return gf_load_tensor(&m->wctx, gf, n);
        }
        ggml_tensor * t     = ggml_new_tensor(m->wctx.ctx, GGML_TYPE_F16, 4, src->ne);
        const size_t  count = (size_t) ggml_nelements(src);
        auto          buf   = std::make_unique<float[]>((count + 1) / 2);
        ggml_fp32_to_fp16_row((const float *) gf_get_data(gf, n.c_str()), (ggml_fp16_t *) buf.get(), (int64_t) count);
        m->wctx.pending.push_back({ t, buf.get(), count * sizeof(ggml_fp16_t), 0 });
        m->wctx.staging.push_back(std::move(buf));
        return t;
    };
    auto conv = [&](const std::string & p) { return VRConv{ kernel(p + ".conv.weight"), gf_load_tensor(&m->wctx, gf, p + ".conv.bias") }; };
    auto floats = [&](const std::string & n) {
        const ggml_tensor * x = ggml_get_tensor(gf.meta, n.c_str());
        const float *       p = (const float *) gf_get_data(gf, n.c_str());
        return x && p ? std::vector<float>(p, p + ggml_nelements(x)) : std::vector<float>();
    };
    const char * names[5] = { "stg1_low_band_net.0.", "stg1_high_band_net.", "stg2_low_band_net.0.", "stg2_high_band_net.", "stg3_full_band_net." };
    bool         ok       = true;
    for (int i = 0; i < 5; i++) {
        const std::string p = names[i];
        VRBase &          n = m->net[i];
        n.enc1              = conv(p + "enc1");
        for (int k = 0; k < 4; k++) {
            const std::string e = p + "enc" + std::to_string(k + 2) + ".conv";
            n.enc[k][0]         = conv(e + "1");
            n.enc[k][1]         = conv(e + "2");
        }
        n.aspp[0] = conv(p + "aspp.conv1.1");
        for (int k = 1; k < 5; k++) {
            n.aspp[k] = conv(p + "aspp.conv" + std::to_string(k + 1));
        }
        n.bottleneck = conv(p + "aspp.bottleneck");
        n.dec4       = conv(p + "dec4.conv1");
        n.dec3       = conv(p + "dec3.conv1");
        n.dec2       = conv(p + "dec2.conv1");
        n.dec1       = conv(p + "dec1.conv1");
        n.squeeze    = conv(p + "lstm_dec2.conv");
        n.dense      = { gf_load_tensor(&m->wctx, gf, p + "lstm_dec2.dense.weight"), gf_load_tensor(&m->wctx, gf, p + "lstm_dec2.dense.bias") };
        for (int d = 0; d < 2; d++) {
            const std::string at = p + "lstm_dec2.lstm.", end = d ? "_l0_reverse" : "_l0";
            n.lstm.in[d]         = gf_load_tensor(&m->wctx, gf, at + "weight_ih" + end);
            n.lstm.in_b[d]       = gf_load_tensor(&m->wctx, gf, at + "bias_ih" + end);
            n.lstm.rec[d]        = floats(at + "weight_hh" + end);
            n.lstm.rec_b[d]      = floats(at + "bias_hh" + end);
        }
        n.lstm.hidden = (int) n.lstm.rec_b[0].size() / 4;
        ok            = ok && n.lstm.hidden > 0 && n.lstm.hidden % 16 == 0;
    }
    m->narrow[0] = conv("stg1_low_band_net.1");
    m->narrow[1] = conv("stg2_low_band_net.1");
    m->out       = kernel("out.weight");
    ok           = ok && wctx_alloc(&m->wctx, m->backend);
    gf_close(&gf);
    if (ok) {
        fprintf(stderr, "[VR] %s: keeps %s, window %d, %d at once\n", m->name.c_str(), m->stems[0].c_str(), VR_WINDOW, VR_BATCH);
    }
    return ok;
}

static void vr_free(VRModel * m) {
    m->mask.release();
    if (m->sched) {
        ggml_backend_sched_free(m->sched);
    }
    wctx_free(&m->wctx);
    if (m->backend) {
        backend_release(m->backend, m->cpu_backend);
    }
    m->sched   = nullptr;
    m->backend = nullptr;
}

static size_t vr_weight_bytes(const VRModel * m) {
    return m->wctx.buffer ? ggml_backend_buffer_get_size(m->wctx.buffer) : 0;
}

// one direction of one window, fed is [steps][4 hidden] with the input side already in, gates in torch order i f g o
static void vr_recur(const VRLstm & l, int d, int steps, const float * fed, float * out) {
    const int          H = l.hidden;
    std::vector<float> h(H, 0.0f), c(H, 0.0f), s((size_t) 4 * H);
    const float *      b   = l.rec_b[d].data();
    auto               sig = [](float v) { return 1.0f / (1.0f + std::exp(-v)); };
    for (int i = 0; i < steps; i++) {
        const int     t = d ? steps - 1 - i : i;
        const float * x = fed + (size_t) t * 4 * H;
        hsvc::dots(l.rec[d].data(), h.data(), 4 * H, H, s.data());
        for (int k = 0; k < H; k++) {
            c[k] = sig(x[H + k] + s[H + k] + b[H + k]) * c[k] + sig(x[k] + s[k] + b[k]) * std::tanh(x[2 * H + k] + s[2 * H + k] + b[2 * H + k]);
            h[k] = sig(x[3 * H + k] + s[3 * H + k] + b[3 * H + k]) * std::tanh(c[k]);
        }
        std::copy(h.begin(), h.end(), out + ((size_t) t * 2 + d) * H);
    }
}

// runs on the cpu in the middle of the graph, the scheduler moves the data over and back
static void vr_lstm_op(ggml_tensor * dst, int ith, int nth, void * data) {
    const VRLstm & l     = *(const VRLstm *) data;
    const int      steps = (int) dst->ne[1], B = (int) dst->ne[2];
    for (int job = ith; job < 2 * B; job += nth) {
        const int     d = job % 2, n = job / 2;
        const float * fed = (const float *) ((const char *) dst->src[d]->data + n * dst->src[d]->nb[2]);
        vr_recur(l, d, steps, fed, (float *) ((char *) dst->data + n * dst->nb[2]));
    }
}

struct VRGraph {
    ggml_context * ctx;

    ggml_tensor * bias(ggml_tensor * x, ggml_tensor * b) const {
        return ggml_add(ctx, x, ggml_reshape_4d(ctx, b, 1, 1, ggml_nelements(b), 1));
    }

    // kernels are [time][freq], the dilations differ between the two
    ggml_tensor * conv(ggml_tensor * x, const VRConv & c, int stride = 1, int dt = 1, int df = 1) const {
        const int k = (int) c.w->ne[0] / 2;
        return bias(ggml_conv_2d_direct(ctx, c.w, x, stride, stride, k * dt, k * df, dt, df), c.b);
    }

    ggml_tensor * relu(ggml_tensor * x, const VRConv & c, int dt = 1, int df = 1) const { return ggml_relu(ctx, conv(x, c, 1, dt, df)); }

    ggml_tensor * grow(ggml_tensor * x, ggml_tensor * skip, const VRConv & c) const {
        x = ggml_interpolate(ctx, x, x->ne[0] * 2, x->ne[1] * 2, x->ne[2], x->ne[3], GGML_SCALE_MODE_BILINEAR | GGML_SCALE_FLAG_ALIGN_CORNERS);
        return relu(ggml_concat(ctx, x, skip, 2), c);
    }

    ggml_tensor * recurrent(ggml_tensor * x, const VRBase & n) const {
        const int64_t T = x->ne[0], F = x->ne[1], B = x->ne[3];
        x               = ggml_reshape_3d(ctx, relu(x, n.squeeze), T, F, B);
        x               = ggml_cont(ctx, ggml_permute(ctx, x, 1, 0, 2, 3));
        ggml_tensor * fed[2];
        for (int d = 0; d < 2; d++) {
            fed[d] = ggml_add(ctx, ggml_mul_mat(ctx, n.lstm.in[d], x), n.lstm.in_b[d]);
        }
        x = ggml_custom_4d(ctx, GGML_TYPE_F32, 2 * n.lstm.hidden, T, B, 1, fed, 2, vr_lstm_op, GGML_N_TASKS_MAX, (void *) &n.lstm);
        x = ggml_relu(ctx, ggml_add(ctx, ggml_mul_mat(ctx, n.dense.w, x), n.dense.b));
        return ggml_reshape_4d(ctx, ggml_cont(ctx, ggml_permute(ctx, x, 1, 0, 2, 3)), T, F, 1, B);
    }

    ggml_tensor * base(ggml_tensor * x, const VRBase & n) const {
        ggml_tensor * e[5];
        e[0] = relu(x, n.enc1);
        for (int k = 0; k < 4; k++) {
            e[k + 1] = ggml_leaky_relu(ctx, conv(e[k], n.enc[k][0], 2), 0.01f, false);
            e[k + 1] = ggml_leaky_relu(ctx, conv(e[k + 1], n.enc[k][1]), 0.01f, false);
        }
        x                  = e[4];
        ggml_tensor * mean = ggml_mean(ctx, ggml_cont(ctx, ggml_permute(ctx, x, 1, 0, 2, 3)));
        mean               = relu(ggml_reshape_4d(ctx, mean, x->ne[0], 1, x->ne[2], x->ne[3]), n.aspp[0]);
        ggml_tensor * all  = ggml_concat(ctx, ggml_repeat(ctx, mean, x), relu(x, n.aspp[1]), 2);
        for (int k = 2; k < 5; k++) {
            all = ggml_concat(ctx, all, relu(x, n.aspp[k], 2 * (k - 1), 4 * (k - 1)), 2);
        }
        x = relu(all, n.bottleneck);
        x = grow(x, e[3], n.dec4);
        x = grow(x, e[2], n.dec3);
        x = grow(x, e[1], n.dec2);
        x = ggml_concat(ctx, x, recurrent(x, n), 2);
        return grow(x, e[0], n.dec1);
    }
};

// mags is [batch][channel][bin][frame] over VR_WINDOW frames, m->mask gets the same without the context frames
static bool vr_run(VRModel * m, const float * mags, int B) {
    const int      bins = m->spec.bins, half = bins / 2, keep = VR_WINDOW - 2 * VR_OFFSET;
    ggml_context * ctx = ggml_init({ 4096 * ggml_tensor_overhead() + ggml_graph_overhead_custom(4096, false), NULL, true });
    ggml_cgraph *  gf  = ggml_new_graph_custom(ctx, 4096, false);
    VRGraph        g{ ctx };

    ggml_tensor * x = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, VR_WINDOW, bins, 2, B);
    ggml_set_input(x);
    auto part = [&](int from) {
        return ggml_cont(ctx, ggml_view_4d(ctx, x, VR_WINDOW, half, 2, B, x->nb[1], x->nb[2], x->nb[3], from * x->nb[1]));
    };
    ggml_tensor * lo = part(0), * hi = part(half);
    ggml_tensor * l1 = g.relu(g.base(lo, m->net[0]), m->narrow[0]), * h1 = g.base(hi, m->net[1]);
    ggml_tensor * l2 = g.relu(g.base(ggml_concat(ctx, lo, l1, 2), m->net[2]), m->narrow[1]);
    ggml_tensor * h2 = g.base(ggml_concat(ctx, hi, h1, 2), m->net[3]);
    ggml_tensor * y  = ggml_concat(ctx, ggml_concat(ctx, x, ggml_concat(ctx, l1, h1, 1), 2), ggml_concat(ctx, l2, h2, 1), 2);
    y                = ggml_conv_2d_direct(ctx, m->out, g.base(y, m->net[4]), 1, 1, 0, 0, 1, 1);
    y                = ggml_cont(ctx, ggml_view_4d(ctx, y, keep, bins, 2, B, y->nb[1], y->nb[2], y->nb[3], VR_OFFSET * y->nb[0]));
    y                = ggml_sigmoid(ctx, y);
    ggml_set_output(y);
    ggml_build_forward_expand(gf, y);

    if (!ggml_backend_sched_alloc_graph(m->sched, gf)) {
        fprintf(stderr, "[VR] FATAL: failed to allocate graph (%d windows)\n", B);
        ggml_free(ctx);
        return false;
    }
    ggml_backend_tensor_set(x, mags, 0, ggml_nbytes(x));
    const bool ok = ggml_backend_sched_graph_compute(m->sched, gf) == GGML_STATUS_SUCCESS;
    if (ok) {
        ggml_backend_tensor_get(y, m->mask.get(m->backend, (size_t) ggml_nelements(y)), 0, ggml_nbytes(y));
    }
    ggml_backend_sched_reset(m->sched);
    ggml_free(ctx);
    return ok;
}

// mix planar [2][L] at 44.1k, out gets the kept stem, what the network takes off is subtracted so everything else stays as it was
static bool vr_separate(VRModel * m, const float * mix, int L, std::vector<std::vector<float>> & out, bool (*cancel)(void *) = nullptr,
                        void * cancel_data = nullptr, const char * label = "", const SepReady & ready = {}) {
    Timer       t_all;
    double      gpu_ms = 0.0;
    const int   bins = m->spec.bins, keep = VR_WINDOW - 2 * VR_OFFSET;
    VRSong      song(m->spec, mix, L);
    const int   windows = (song.frames + keep - 1) / keep, total = (windows + VR_BATCH - 1) / VR_BATCH;
    const float level   = song.loudest();

    const size_t                      one = (size_t) 2 * bins * VR_WINDOW;
    std::array<std::vector<float>, 2> mags;
    auto                              prepare = [&](int n) {
        std::vector<float> & x = mags[n % 2];
        x.assign(one * VR_BATCH, 0.0f);
        for (int b = 0; b < VR_BATCH; b++) {
            song.magnitudes((n * VR_BATCH + b) * keep - VR_OFFSET, VR_WINDOW, level > 0.0f ? 1.0f / level : 0.0f, x.data() + b * one);
        }
        return *std::max_element(x.begin(), x.end()) > 0.0f;
    };
    const SepPeek peek = [&](int, int from, int n, float * dst) {
        for (int ch = 0; ch < 2; ch++) {
            const float * a = mix + (size_t) ch * L + from, * b = song.taken[ch].data() + from;
            for (int k = 0; k < n; k++) {
                dst[(size_t) ch * n + k] = a[k] - b[k];
            }
        }
    };
    // takes the masks along, the graph overwrites them while this runs
    std::vector<float> held;
    auto               finish = [&](int n, bool loud) {
        const int from = n * VR_BATCH * keep, to = (std::min)(song.frames, from + VR_BATCH * keep);
        if (loud) {
            song.take(from, to, keep, held.data());
        }
        const int upto = (std::min)(L, song.settle(to));
        if (ready && upto > 0) {
            ready(upto, peek);
        }
    };

    std::future<bool> next = std::async(std::launch::async, prepare, 0);
    std::future<void> post;
    for (int n = 0; n < total; n++) {
        if (cancel && cancel(cancel_data)) {
            return false;
        }
        const bool loud = next.get();
        if (n + 1 < total) {
            next = std::async(std::launch::async, prepare, n + 1);
        }
        if (loud) {
            Timer t;
            if (!vr_run(m, mags[n % 2].data(), VR_BATCH)) {
                return false;
            }
            gpu_ms += t.ms();
        }
        if (post.valid()) {
            post.get();
        }
        if (loud) {
            const float * p = m->mask.get(m->backend, 0);
            held.assign(p, p + (size_t) VR_BATCH * 2 * bins * keep);
        }
        post = std::async(std::launch::async, finish, n, loud);
        ace_progress("separate", n + 1, total, label);
    }
    post.get();
    out.assign(1, std::vector<float>((size_t) 2 * L));
    peek(0, 0, L, out[0].data());
    m->mask.release();
    fprintf(stderr, "[VR] %s: %d windows, %.1fs of audio in %.2fs (network %.2fs)\n", m->name.c_str(), windows, (double) L / 44100.0,
            t_all.ms() / 1000.0, gpu_ms / 1000.0);
    return true;
}
