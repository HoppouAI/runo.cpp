// qwen3 asr audio encoder, 8 second windows that never look at each other, a few of them per graph
#pragma once

#include "mel.h"

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"

#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace runo::words {

class Ear {
  public:
    static constexpr int kChunk = 100, kPerChunk = 13, kChunks = 8, kWindow = kChunk * kChunks, kSlots = kPerChunk * kChunks, kBatch = 4;

    Ear(const std::string & path, const std::string & device) {
        ggml_context *   meta = nullptr;
        gguf_init_params params{ true, &meta };
        gguf_context *   gf = gguf_init_from_file(path.c_str(), params);
        if (!gf) throw std::runtime_error("cannot read " + path);
        weights = meta;
        try {
            auto u32 = [&](const char * key) {
                const int64_t id = gguf_find_key(gf, key);
                if (id < 0) throw std::runtime_error(std::string("the listening model has no ") + key);
                return (int) gguf_get_val_u32(gf, id);
            };
            width = u32("clip.audio.embedding_length");
            out   = u32("clip.audio.projection_dim");
            heads = u32("clip.audio.attention.head_count");
            if (u32("clip.audio.num_mel_bins") != kMels) throw std::runtime_error("the listening model wants another kind of spectrogram");
            const int          layers = u32("clip.audio.block_count");
            ggml_backend_dev_t dev    = device.empty() || device == "CPU" ? nullptr : ggml_backend_dev_by_name(device.c_str());
            cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
            gpu = dev ? ggml_backend_dev_init(dev, nullptr) : cpu;
            if (!cpu || !gpu) throw std::runtime_error("no backend for the listening model");
            buffer = ggml_backend_alloc_ctx_tensors(meta, gpu);
            if (!buffer) throw std::runtime_error("out of memory loading the listening model");
            std::ifstream     file(std::filesystem::u8path(path), std::ios::binary);
            std::vector<char> bytes;
            for (int64_t i = 0; i < gguf_get_n_tensors(gf); i++) {
                ggml_tensor * t = ggml_get_tensor(meta, gguf_get_tensor_name(gf, i));
                bytes.resize(ggml_nbytes(t));
                file.seekg((std::streamoff) (gguf_get_data_offset(gf) + gguf_get_tensor_offset(gf, i)));
                file.read(bytes.data(), (std::streamsize) bytes.size());
                if (!file) throw std::runtime_error("the listening model file is cut short");
                ggml_backend_tensor_set(t, bytes.data(), 0, bytes.size());
            }
            gguf_free(gf);
            gf = nullptr;
            for (int i = 0; i < 3; i++) conv[i] = pair("a.conv2d." + std::to_string(i + 1));
            conv_out  = get("a.conv_out.weight");
            positions = get("a.position_embd.weight");
            post      = pair("a.post_ln");
            up        = pair("mm.a.mlp.1");
            down      = pair("mm.a.mlp.2");
            for (int i = 0; i < layers; i++) {
                const std::string p = "a.blk." + std::to_string(i) + ".";
                blocks.push_back({ pair(p + "ln1"), pair(p + "attn_q"), pair(p + "attn_k"), pair(p + "attn_v"), pair(p + "attn_out"), pair(p + "ln2"), pair(p + "ffn_up"), pair(p + "ffn_down") });
            }
            ggml_backend_t             backends[2] = { gpu, cpu };
            ggml_backend_buffer_type_t bufts[2]    = { ggml_backend_get_default_buffer_type(gpu), ggml_backend_get_default_buffer_type(cpu) };
            sched = ggml_backend_sched_new(backends, bufts, gpu == cpu ? 1 : 2, kNodes, false, true);
            if (!sched) throw std::runtime_error("no scheduler for the listening model");
        } catch (...) {
            if (gf) gguf_free(gf);
            close();
            throw;
        }
    }
    ~Ear() { close(); }
    Ear(const Ear &)             = delete;
    Ear & operator=(const Ear &) = delete;

    size_t bytes() const { return buffer ? ggml_backend_buffer_get_size(buffer) : 0; }
    int    size() const { return out; }

    static int tokens(int frames) { return frames / kChunk * kPerChunk + (frames % kChunk + 7) / 8; }

    // rows of size() floats for every piece
    std::vector<std::vector<float>> hear(const std::vector<Mel> & pieces, const std::function<void()> & step) {
        struct Window {
            size_t piece;
            int    frame, frames, row;
        };
        std::vector<Window>             windows;
        std::vector<std::vector<float>> rows(pieces.size());
        for (size_t p = 0; p < pieces.size(); p++) {
            rows[p].resize((size_t) tokens(pieces[p].frames) * out);
            for (int f = 0; f < pieces[p].frames; f += kWindow) windows.push_back({ p, f, std::min(kWindow, pieces[p].frames - f), f / kChunk * kPerChunk });
        }
        for (size_t at = 0; at < windows.size(); at += kBatch) {
            step();
            const int          count = (int) std::min<size_t>(kBatch, windows.size() - at);
            std::vector<float> in((size_t) count * kWindow * kMels, 0.0f);
            std::vector<int>   used;
            for (int b = 0; b < count; b++) {
                const Window & w   = windows[at + b];
                const Mel &    mel = pieces[w.piece];
                used.push_back(tokens(w.frames));
                for (int f = 0; f < w.frames; f++) {
                    float * chunk = in.data() + ((size_t) b * kChunks + f / kChunk) * kChunk * kMels;
                    for (int m = 0; m < kMels; m++) chunk[(size_t) m * kChunk + f % kChunk] = mel.data[(size_t) (w.frame + f) * kMels + m];
                }
            }
            const std::vector<float> heard = forward(in, used);
            for (int b = 0; b < count; b++) {
                const Window & w = windows[at + b];
                memcpy(rows[w.piece].data() + (size_t) w.row * out, heard.data() + (size_t) b * kSlots * out, (size_t) used[b] * out * sizeof(float));
            }
        }
        return rows;
    }

  private:
    static constexpr int kNodes = 4096;
    struct Pair {
        ggml_tensor *w, *b;
    };
    struct Block {
        Pair ln1, q, k, v, o, ln2, up, down;
    };
    ggml_context *        weights = nullptr;
    ggml_backend_t        gpu = nullptr, cpu = nullptr;
    ggml_backend_buffer_t buffer = nullptr;
    ggml_backend_sched_t  sched  = nullptr;
    int                   width = 0, out = 0, heads = 0;
    Pair                  conv[3] = {}, post = {}, up = {}, down = {};
    ggml_tensor *         conv_out = nullptr, *positions = nullptr;
    std::vector<Block>    blocks;

    void close() {
        if (sched) ggml_backend_sched_free(sched);
        if (buffer) ggml_backend_buffer_free(buffer);
        if (weights) ggml_free(weights);
        if (gpu && gpu != cpu) ggml_backend_free(gpu);
        if (cpu) ggml_backend_free(cpu);
        sched   = nullptr;
        buffer  = nullptr;
        weights = nullptr;
        gpu = cpu = nullptr;
    }
    ggml_tensor * get(const std::string & name) const {
        ggml_tensor * t = ggml_get_tensor(weights, name.c_str());
        if (!t) throw std::runtime_error("the listening model has no tensor " + name);
        return t;
    }
    Pair pair(const std::string & name) const { return { get(name + ".weight"), get(name + ".bias") }; }

    // in is [chunk, mel, 1, chunks], back come kSlots rows per window
    std::vector<float> forward(const std::vector<float> & in, const std::vector<int> & used) {
        const int    B = (int) used.size(), C = width, D = C / heads, T = kSlots;
        ggml_init_params ip{ ggml_tensor_overhead() * kNodes + ggml_graph_overhead_custom(kNodes, false), nullptr, true };
        ggml_context *   ctx  = ggml_init(ip);
        struct Free {
            ggml_context * c;
            ~Free() { ggml_free(c); }
        } tidy{ ctx };
        auto lin  = [&](ggml_tensor * x, const Pair & p) { return ggml_add(ctx, ggml_mul_mat(ctx, p.w, x), p.b); };
        auto norm = [&](ggml_tensor * x, const Pair & p) { return ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, x, 1e-5f), p.w), p.b); };
        ggml_tensor * x = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, kChunk, kMels, 1, (int64_t) kChunks * B);
        ggml_set_input(x);
        ggml_tensor * input = x;
        ggml_tensor * mask  = nullptr;
        for (int n : used)
            if (n < T && !mask) mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, T, T, 1, B);
        if (mask) ggml_set_input(mask);
        for (const Pair & c : conv) x = ggml_gelu_erf(ctx, ggml_add(ctx, ggml_conv_2d(ctx, c.w, x, 2, 2, 1, 1, 1, 1), c.b));
        x = ggml_cont(ctx, ggml_permute(ctx, x, 2, 0, 1, 3));
        x = ggml_mul_mat(ctx, conv_out, ggml_reshape_3d(ctx, x, x->ne[0] * x->ne[1], x->ne[2], x->ne[3]));
        x = ggml_add(ctx, x, ggml_view_2d(ctx, positions, C, kPerChunk, positions->nb[1], 0));
        x = ggml_reshape_3d(ctx, x, C, T, B);
        for (const Block & l : blocks) {
            ggml_tensor * h    = norm(x, l.ln1);
            auto          part = [&](const Pair & p) { return ggml_permute(ctx, ggml_reshape_4d(ctx, lin(h, p), D, heads, T, B), 0, 2, 1, 3); };
            ggml_tensor * a    = ggml_flash_attn_ext(ctx, part(l.q), part(l.k), part(l.v), mask, 1.0f / std::sqrt((float) D), 0.0f, 0.0f);
            ggml_flash_attn_ext_set_prec(a, GGML_PREC_F32);
            x = ggml_add(ctx, x, lin(ggml_reshape_3d(ctx, a, C, T, B), l.o));
            x = ggml_add(ctx, x, lin(ggml_gelu_erf(ctx, lin(norm(x, l.ln2), l.up)), l.down));
        }
        x = lin(ggml_gelu_erf(ctx, lin(norm(x, post), up)), down);
        ggml_set_output(x);
        ggml_cgraph * graph = ggml_new_graph_custom(ctx, kNodes, false);
        ggml_build_forward_expand(graph, x);
        ggml_backend_sched_reset(sched);
        if (!ggml_backend_sched_alloc_graph(sched, graph)) throw std::runtime_error("out of memory listening to the audio");
        ggml_backend_tensor_set(input, in.data(), 0, in.size() * sizeof(float));
        if (mask) {
            const ggml_fp16_t        open = ggml_fp32_to_fp16(0.0f), shut = ggml_fp32_to_fp16(-std::numeric_limits<float>::infinity());
            std::vector<ggml_fp16_t> m((size_t) T * T * B, open);
            // rows past the end still look at the real ones, or their softmax turns into nan
            for (int b = 0; b < B; b++)
                for (int q = 0; q < T; q++)
                    for (int k = used[b]; k < T; k++) m[((size_t) b * T + q) * T + k] = shut;
            ggml_backend_tensor_set(mask, m.data(), 0, m.size() * sizeof(ggml_fp16_t));
        }
        if (ggml_backend_sched_graph_compute(sched, graph) != GGML_STATUS_SUCCESS) throw std::runtime_error("the listening model failed to run");
        std::vector<float> rows((size_t) T * B * out);
        ggml_backend_tensor_get(x, rows.data(), 0, rows.size() * sizeof(float));
        ggml_backend_sched_reset(sched);
        return rows;
    }
};

}  // namespace runo::words
