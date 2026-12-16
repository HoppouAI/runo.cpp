#pragma once
// audio-projector.h: flash latents [frames, 128] to lm input rows [frames, 2048] for the audio tokenizer

#include "backend.h"
#include "gguf-weights.h"

#include <string>
#include <vector>

struct AudioProjector {
    struct ggml_tensor *w0, *b0, *w1, *b1, *w2, *b2;
    std::vector<float>  mean, std, slot;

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

static bool audio_projector_load(AudioProjector * m, const char * path) {
    GGUFModel gf = {};
    if (!gf_load(&gf, path)) {
        return false;
    }
    m->backends = backend_init("AudioProjector");
    m->sched    = backend_sched_new(m->backends, 256);
    wctx_init(&m->weights, 8);
    auto row = [&](const char * name, std::vector<float> & out) {
        struct ggml_tensor * t = ggml_get_tensor(gf.meta, name);
        const float *        p = (const float *) gf_get_data(gf, name);
        out.assign(p, p + ggml_nelements(t));
    };
    row("norm.mean", m->mean);
    row("norm.std", m->std);
    row("slot", m->slot);
    m->w0 = gf_load_tensor_f32(&m->weights, gf, "net.0.weight");
    m->b0 = gf_load_tensor_f32(&m->weights, gf, "net.0.bias");
    m->w1 = gf_load_tensor_f32(&m->weights, gf, "net.2.weight");
    m->b1 = gf_load_tensor_f32(&m->weights, gf, "net.2.bias");
    m->w2 = gf_load_tensor_f32(&m->weights, gf, "net.4.weight");
    m->b2 = gf_load_tensor_f32(&m->weights, gf, "net.4.bias");
    if (!wctx_alloc(&m->weights, m->backends.backend)) {
        return false;
    }
    gf_close(&gf);
    m->loaded = true;
    return true;
}

static void audio_projector_build(AudioProjector * m, int frames) {
    if (m->graph_ctx) {
        ggml_backend_sched_reset(m->sched);
        ggml_free(m->graph_ctx);
    }
    m->graph_memory.resize(ggml_tensor_overhead() * 64 + ggml_graph_overhead_custom(64, false));
    struct ggml_init_params params = { m->graph_memory.size(), m->graph_memory.data(), true };
    struct ggml_context *   ctx    = ggml_init(params);
    m->input                       = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, (int64_t) m->mean.size(), frames);
    ggml_set_input(m->input);
    struct ggml_tensor * h = ggml_gelu_erf(ctx, ggml_add(ctx, ggml_mul_mat(ctx, m->w0, m->input), m->b0));
    h                      = ggml_gelu_erf(ctx, ggml_add(ctx, ggml_mul_mat(ctx, m->w1, h), m->b1));
    h                      = ggml_add(ctx, ggml_mul_mat(ctx, m->w2, h), m->b2);
    ggml_set_output(h);
    m->output = h;
    m->graph  = ggml_new_graph_custom(ctx, 64, false);
    ggml_build_forward_expand(m->graph, m->output);
    if (!ggml_backend_sched_alloc_graph(m->sched, m->graph)) {
        fprintf(stderr, "[AudioProjector] FATAL: graph allocation failed for %d frames\n", frames);
        runo::fatal();
    }
    m->graph_ctx    = ctx;
    m->graph_frames = frames;
}

// latent rows are frames with the channel fastest, the output too
static std::vector<float> audio_projector_run(AudioProjector * m, const float * latent, int frames) {
    const int in = (int) m->mean.size();
    if (m->graph_frames != frames) {
        audio_projector_build(m, frames);
    }
    std::vector<float> x((size_t) frames * in);
    for (int t = 0; t < frames; t++) {
        for (int c = 0; c < in; c++) {
            x[(size_t) t * in + c] = (latent[(size_t) t * in + c] - m->mean[c]) / m->std[c];
        }
    }
    ggml_backend_tensor_set(m->input, x.data(), 0, x.size() * sizeof(float));
    ggml_backend_sched_graph_compute(m->sched, m->graph);
    std::vector<float> y((size_t) frames * m->slot.size());
    ggml_backend_tensor_get(m->output, y.data(), 0, y.size() * sizeof(float));
    return y;
}

static void audio_projector_free(AudioProjector * m) {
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
