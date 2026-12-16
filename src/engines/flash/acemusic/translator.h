#pragma once
// translator.h: yue2 vae latents [frames, 64] to flash latents [frames, 128], a dilated conv net

#include "backend.h"
#include "gguf-weights.h"

#include <string>
#include <vector>

struct TranslatorBlock {
    struct ggml_tensor *norm_w, *norm_b, *conv_w, *conv_b, *mix_w, *mix_b;
    int                 dilation;
};

struct Translator {
    struct ggml_tensor *         inp_w, *inp_b, *out_norm_w, *out_norm_b, *out_w, *out_b;
    std::vector<TranslatorBlock> blocks;
    std::vector<float>           yue_mean, yue_std, flash_mean, flash_std;
    int                          groups = 8;

    BackendPair          backends;
    ggml_backend_sched_t sched = NULL;
    WeightCtx            weights;

    struct ggml_context * graph_ctx = NULL;
    std::vector<uint8_t>  graph_memory;
    struct ggml_cgraph *  graph = NULL;
    struct ggml_tensor *  input = NULL, *output = NULL;
    int                   graph_frames = 0;
    bool                  loaded       = false;
};

static bool translator_load(Translator * m, const char * path) {
    GGUFModel gf = {};
    if (!gf_load(&gf, path)) {
        return false;
    }
    const int depth = (int) gf_get_u32(gf, "translator.depth");
    m->groups       = (int) gf_get_u32(gf, "translator.groups");
    m->backends     = backend_init("Translator");
    m->sched        = backend_sched_new(m->backends, 2048);
    wctx_init(&m->weights, 16 + depth * 6);
    auto load = [&](const std::string & name) {
        return gf_load_tensor(&m->weights, gf, name);
    };
    auto row = [&](const char * name, std::vector<float> & out) {
        struct ggml_tensor * t = ggml_get_tensor(gf.meta, name);
        const float *        p = (const float *) gf_get_data(gf, name);
        out.assign(p, p + ggml_nelements(t));
    };
    row("norm.yue_mean", m->yue_mean);
    row("norm.yue_std", m->yue_std);
    row("norm.flash_mean", m->flash_mean);
    row("norm.flash_std", m->flash_std);
    m->inp_w = load("inp.weight");
    m->inp_b = load("inp.bias");
    m->blocks.resize(depth);
    static const int dilations[4] = { 1, 2, 4, 8 };
    for (int i = 0; i < depth; i++) {
        const std::string p = "blocks." + std::to_string(i);
        TranslatorBlock & b = m->blocks[i];
        b.norm_w            = load(p + ".norm.weight");
        b.norm_b            = load(p + ".norm.bias");
        b.conv_w            = load(p + ".conv.weight");
        b.conv_b            = load(p + ".conv.bias");
        b.mix_w             = load(p + ".mix.weight");
        b.mix_b             = load(p + ".mix.bias");
        b.dilation          = dilations[i % 4];
    }
    m->out_norm_w = load("out.0.weight");
    m->out_norm_b = load("out.0.bias");
    m->out_w      = load("out.1.weight");
    m->out_b      = load("out.1.bias");
    if (!wctx_alloc(&m->weights, m->backends.backend)) {
        return false;
    }
    gf_close(&gf);
    m->loaded = true;
    return true;
}

// x is [frames, channels, 1], the kernel [taps, in, out]
static struct ggml_tensor * translator_conv(struct ggml_context * ctx,
                                            struct ggml_tensor *  w,
                                            struct ggml_tensor *  b,
                                            struct ggml_tensor *  x,
                                            int                   dilation) {
    const int            padding = (int) (w->ne[0] / 2) * dilation;
    struct ggml_tensor * y       = ggml_conv_1d(ctx, w, x, 1, padding, dilation);
    return ggml_add(ctx, y, ggml_reshape_3d(ctx, b, 1, b->ne[0], 1));
}

static struct ggml_tensor * translator_norm(struct ggml_context * ctx,
                                            struct ggml_tensor *  w,
                                            struct ggml_tensor *  b,
                                            struct ggml_tensor *  x,
                                            int                   groups) {
    struct ggml_tensor * y = ggml_group_norm(ctx, ggml_reshape_4d(ctx, x, x->ne[0], 1, x->ne[1], 1), groups, 1e-5f);
    y                      = ggml_add(ctx, ggml_mul(ctx, y, ggml_reshape_4d(ctx, w, 1, 1, w->ne[0], 1)), ggml_reshape_4d(ctx, b, 1, 1, b->ne[0], 1));
    return ggml_reshape_3d(ctx, y, x->ne[0], x->ne[1], 1);
}

static void translator_build(Translator * m, int frames) {
    if (m->graph_ctx) {
        ggml_backend_sched_reset(m->sched);
        ggml_free(m->graph_ctx);
    }
    m->graph_memory.resize(ggml_tensor_overhead() * 2048 + ggml_graph_overhead_custom(2048, false));
    struct ggml_init_params params = { m->graph_memory.size(), m->graph_memory.data(), true };
    struct ggml_context *   ctx    = ggml_init(params);

    m->input = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, frames, (int64_t) m->yue_mean.size(), 1);
    ggml_set_input(m->input);
    struct ggml_tensor * h = translator_conv(ctx, m->inp_w, m->inp_b, m->input, 1);
    for (const TranslatorBlock & b : m->blocks) {
        struct ggml_tensor * y = translator_norm(ctx, b.norm_w, b.norm_b, h, m->groups);
        y                      = ggml_gelu_erf(ctx, translator_conv(ctx, b.conv_w, b.conv_b, y, b.dilation));
        h                      = ggml_add(ctx, h, translator_conv(ctx, b.mix_w, b.mix_b, y, 1));
    }
    h = translator_conv(ctx, m->out_w, m->out_b, translator_norm(ctx, m->out_norm_w, m->out_norm_b, h, m->groups), 1);
    ggml_set_output(h);
    m->output = h;
    m->graph  = ggml_new_graph_custom(ctx, 2048, false);
    ggml_build_forward_expand(m->graph, m->output);
    if (!ggml_backend_sched_alloc_graph(m->sched, m->graph)) {
        fprintf(stderr, "[Translator] FATAL: graph allocation failed for %d frames\n", frames);
        runo::fatal();
    }
    m->graph_ctx    = ctx;
    m->graph_frames = frames;
}

// rows are frames with the channel fastest, as numpy stores [frames, 64]
static std::vector<float> translator_run(Translator * m, const float * yue, int frames) {
    const int in = (int) m->yue_mean.size(), out = (int) m->flash_mean.size();
    if (m->graph_frames != frames) {
        translator_build(m, frames);
    }
    std::vector<float> x((size_t) frames * in);
    for (int t = 0; t < frames; t++) {
        for (int c = 0; c < in; c++) {
            x[(size_t) c * frames + t] = (yue[(size_t) t * in + c] - m->yue_mean[c]) / m->yue_std[c];
        }
    }
    ggml_backend_tensor_set(m->input, x.data(), 0, x.size() * sizeof(float));
    ggml_backend_sched_graph_compute(m->sched, m->graph);
    std::vector<float> y((size_t) frames * out), latent((size_t) frames * out);
    ggml_backend_tensor_get(m->output, y.data(), 0, y.size() * sizeof(float));
    for (int t = 0; t < frames; t++) {
        for (int c = 0; c < out; c++) {
            latent[(size_t) t * out + c] = y[(size_t) c * frames + t] * m->flash_std[c] + m->flash_mean[c];
        }
    }
    return latent;
}

static void translator_free(Translator * m) {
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
