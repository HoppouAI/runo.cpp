#pragma once
// dit-lora.h: a lora on the Flash DiT, applied next to the weights at run time so they stay untouched

#include "dit.h"
#include "flash/safetensors.h"

#include <map>
#include <stdexcept>
#include <string>
#include <vector>

// one weight the lora touches, first is where the weight starts in the lora's input columns
struct DitLoraTarget {
    struct ggml_tensor * weight;
    int64_t              first;
};

static std::vector<DitLoraTarget> dit_lora_targets(Dit * m, std::string name) {
    for (const char * prefix : { "base_model.model.", "diffusion_model.", "module." }) {
        if (name.rfind(prefix, 0) == 0) name = name.substr(strlen(prefix));
    }
    const std::string full = name;
    auto              fail = [&]() { return std::runtime_error("the lora targets " + full + ", which the dit does not have"); };
    const size_t      at   = name.find("layers.");
    if (at != std::string::npos) {
        const std::string before = name.substr(0, at);
        DitTower &        t      = before.find("prompt_encoder") != std::string::npos ? m->prompt :
                                   before.find("lyric") != std::string::npos          ? m->lyric :
                                                                                        m->backbone;
        size_t       used  = 0;
        const size_t digit = at + 7;
        if (digit >= name.size() || !isdigit((unsigned char) name[digit])) throw fail();
        const size_t layer = (size_t) std::stoul(name.substr(digit), &used);
        if (layer >= t.layers.size() || digit + used + 1 >= name.size()) throw fail();
        const DitLayer &                                  l = t.layers[layer];
        const std::map<std::string, struct ggml_tensor *> parts = {
            { "mlp.gate_proj", l.gate },         { "mlp.up_proj", l.up },           { "mlp.down_proj", l.down },
            { "self_attn.q_proj", l.q },         { "self_attn.k_proj", l.k },       { "self_attn.v_proj", l.v },
            { "self_attn.o_proj", l.o },         { "linear_attn.in_proj_qkv", l.qkv }, { "linear_attn.in_proj_z", l.z },
            { "linear_attn.in_proj_a", l.a },    { "linear_attn.in_proj_b", l.b },  { "linear_attn.out_proj", l.out },
        };
        const auto part = parts.find(name.substr(digit + used + 1));
        if (part == parts.end() || !part->second) throw fail();
        return { { part->second, 0 } };
    }
    if (name.rfind("model.", 0) == 0) name = name.substr(6);
    if (name.rfind("embeddings.", 0) == 0) name = name.substr(11);
    if (name == "proj_in") return { { m->in_target, 0 }, { m->in_static, m->in_target->ne[0] } };
    const std::map<std::string, struct ggml_tensor *> single = {
        { "target_proj", m->target_w }, { "src_proj", m->src_w },   { "prompt_proj", m->prompt_w }, { "lyric_proj", m->lyric_w },
        { "proj_out", m->out_w },       { "flow_head", m->flow_w }, { "t_embed.mlp.0", m->t0_w },   { "t_embed.mlp.2", m->t2_w },
        { "ace_music_token_proj", m->music_proj },
    };
    const auto one = single.find(name);
    if (one == single.end()) throw fail();
    return { { one->second, 0 } };
}

static void dit_lora_free(Dit * m) {
    if (m->lora.buffer) ggml_backend_buffer_free(m->lora.buffer);
    if (m->lora.ctx) ggml_free(m->lora.ctx);
    m->lora        = {};
    m->graph_audio = -1;
}

static void dit_lora_load(Dit * m, const std::string & path) {
    dit_lora_free(m);
    const flash::SafeTensors st = flash::read_safetensors(path);
    if (flash::lora_for(st) == flash::LoraFor::lm) throw std::runtime_error(path + " is not a lora for the flash dit, send language model loras as lora");
    const flash::LoraStrength strength = flash::lora_strength(st, path);

    struct Names {
        std::string a, b, alpha;
    };
    std::map<std::string, Names> modules;
    for (auto & [key, _] : st.header.items()) {
        if (key == "__metadata__") continue;
        if (key.find("dora_scale") != std::string::npos || key.find("lora_magnitude") != std::string::npos) throw std::runtime_error("dora adapters do not work on the flash dit, only plain loras");
        if (key.find(".lokr_") != std::string::npos || key.find(".hada_") != std::string::npos) throw std::runtime_error("lokr and loha adapters do not work on the flash dit, only plain loras");
        bool found = false;
        // our own trainer writes 3/mlp/up_proj/A
        if (isdigit((unsigned char) key[0]) && key.size() > 2 && key[key.size() - 2] == '/' && (key.back() == 'A' || key.back() == 'B')) {
            std::string module = "layers." + key.substr(0, key.size() - 2);
            for (char & c : module) c = c == '/' ? '.' : c;
            (key.back() == 'A' ? modules[module].a : modules[module].b) = key, found = true;
        }
        for (const char * mark : { ".lora_A.", ".lora_down.", ".lora.down." }) {
            const size_t end = key.find(mark);
            if (end != std::string::npos) modules[key.substr(0, end)].a = key, found = true;
        }
        for (const char * mark : { ".lora_B.", ".lora_up.", ".lora.up." }) {
            const size_t end = key.find(mark);
            if (end != std::string::npos) modules[key.substr(0, end)].b = key, found = true;
        }
        const size_t alpha = key.rfind(".alpha");
        if (!found && alpha != std::string::npos && alpha + 6 == key.size()) modules[key.substr(0, alpha)].alpha = key, found = true;
        if (!found) throw std::runtime_error("the lora has " + key + ", which this engine cannot use");
    }

    struct Ready {
        struct ggml_tensor *     weight;
        flash::Matrix            a, b;
    };
    std::vector<Ready> ready;
    for (auto & [module, names] : modules) {
        if (names.a.empty() || names.b.empty()) throw std::runtime_error(module + " is missing half of its lora");
        const flash::Matrix a = flash::matrix(st, names.a);
        flash::Matrix       b = flash::matrix(st, names.b);
        if (a.rows != b.cols) throw std::runtime_error(module + " has mismatched lora halves");
        const double own = names.alpha.empty() ? 0.0 : (double) flash::matrix(st, names.alpha).v[0];
        const float  s   = (float) (own > 0 ? own / (double) a.rows : strength.scale(a.rows));
        for (float & v : b.v) v *= s;
        const std::vector<DitLoraTarget> targets = dit_lora_targets(m, module);
        int64_t                          width   = 0;
        for (const DitLoraTarget & t : targets) width += t.weight->ne[0];
        if (a.cols != width) throw std::runtime_error(module + " reads " + std::to_string(a.cols) + " values, the dit has " + std::to_string(width));
        for (const DitLoraTarget & t : targets) {
            if (b.rows != t.weight->ne[1]) throw std::runtime_error(module + " writes " + std::to_string(b.rows) + " values, the dit has " + std::to_string(t.weight->ne[1]));
            flash::Matrix part;
            part.rows = a.rows;
            part.cols = t.weight->ne[0];
            part.v.resize((size_t) (part.rows * part.cols));
            for (int64_t r = 0; r < part.rows; r++) std::copy_n(&a.v[(size_t) (r * a.cols + t.first)], (size_t) part.cols, &part.v[(size_t) (r * part.cols)]);
            ready.push_back({ t.weight, std::move(part), b });
        }
    }
    if (ready.empty()) throw std::runtime_error(path + " has no lora weights");

    struct ggml_init_params params = { ggml_tensor_overhead() * (ready.size() * 2 + 1), nullptr, true };
    DitLora                 lora;
    lora.ctx = ggml_init(params);
    for (const Ready & r : ready) {
        lora.parts[r.weight] = { ggml_new_tensor_2d(lora.ctx, GGML_TYPE_F16, r.a.cols, r.a.rows), ggml_new_tensor_2d(lora.ctx, GGML_TYPE_F16, r.b.cols, r.b.rows) };
    }
    lora.buffer = ggml_backend_alloc_ctx_tensors(lora.ctx, m->backends.backend);
    if (!lora.buffer) {
        ggml_free(lora.ctx);
        throw std::runtime_error("not enough graphics memory left for the dit lora");
    }
    // the weights are never written to, usage weights keeps the scheduler running them on the gpu
    ggml_backend_buffer_set_usage(lora.buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    std::vector<ggml_fp16_t> half;
    auto                     put = [&](struct ggml_tensor * t, const flash::Matrix & x) {
        half.resize(x.v.size());
        ggml_fp32_to_fp16_row(x.v.data(), half.data(), (int64_t) x.v.size());
        ggml_backend_tensor_set(t, half.data(), 0, ggml_nbytes(t));
    };
    for (const Ready & r : ready) {
        put(lora.parts[r.weight].first, r.a);
        put(lora.parts[r.weight].second, r.b);
    }
    lora.path = path;
    fprintf(stderr, "[DiT] lora %s: %zu weights, %.0f MB\n", path.c_str(), lora.parts.size(), (double) ggml_backend_buffer_get_size(lora.buffer) / 1048576.0);
    m->lora = std::move(lora);
}

// true when anything changed, text encodings made before that are stale
static bool dit_use_lora(Dit * m, const std::string & path, float scale) {
    const bool off = path.empty() || scale == 0.0f;
    if (off ? m->lora.path.empty() : m->lora.path == path && m->lora.scale == scale) return false;
    if (off) {
        dit_lora_free(m);
        fprintf(stderr, "[DiT] lora off\n");
        return true;
    }
    if (m->lora.path != path) dit_lora_load(m, path);
    m->lora.scale  = scale;
    m->graph_audio = -1;
    fprintf(stderr, "[DiT] lora at %.2f\n", scale);
    return true;
}
