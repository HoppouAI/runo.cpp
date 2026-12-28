#include "flash/lora.h"
#include "flash/safetensors.h"

#include <ggml.h>
#include <gguf.h>
#include <llama.h>
#include <nlohmann/json.hpp>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>
#include <stdexcept>
#include <vector>

namespace flash {
namespace {

using json = nlohmann::json;

std::string meta(const llama_model * model, const std::string & key) {
    char buf[256];
    return llama_model_meta_val_str(model, key.c_str(), buf, sizeof(buf)) >= 0 ? std::string(buf) : std::string();
}

int meta_int(const llama_model * model, const std::string & key) {
    const std::string v = meta(model, key);
    return v.empty() ? 0 : std::atoi(v.c_str());
}

const std::map<std::string, std::string> NAMES = {
    { "self_attn.q_proj", "attn_q" },   { "self_attn.k_proj", "attn_k" }, { "self_attn.v_proj", "attn_v" },
    { "self_attn.o_proj", "attn_output" }, { "mlp.gate_proj", "ffn_gate" }, { "mlp.up_proj", "ffn_up" },
    { "mlp.down_proj", "ffn_down" },   { "linear_attn.out_proj", "ssm_out" },
};

// peft calls layer 3's weights base_model.model.model.layers.3.mlp.up_proj.lora_A.weight, the trainer 3/mlp/up_proj/A
void rename_peft(json & header) {
    json out = json::object();
    for (auto & [key, info] : header.items()) {
        const size_t at = key.find("layers."), end = key.rfind(".lora_");
        if (at == std::string::npos || end == std::string::npos || end < at + 7 || end + 6 >= key.size()) {
            out[key] = info;
            continue;
        }
        std::string name = key.substr(at + 7, end - at - 7);
        for (char & c : name) c = c == '.' ? '/' : c;
        out[name + "/" + key[end + 6]] = info;
    }
    header = std::move(out);
}

// llama.cpp fuses in_proj_qkv with in_proj_z and in_proj_b with in_proj_a, so their loras stack into one of twice the rank
void fuse(const Matrix & a1, const Matrix & b1, const Matrix & a2, const Matrix & b2, Matrix & a, Matrix & b) {
    if (a1.cols != a2.cols) throw std::runtime_error("two loras that share a weight read different widths");
    a.rows = a1.rows + a2.rows;
    a.cols = a1.cols;
    a.v    = a1.v;
    a.v.insert(a.v.end(), a2.v.begin(), a2.v.end());
    b.rows = b1.rows + b2.rows;
    b.cols = b1.cols + b2.cols;
    b.v.assign((size_t) (b.rows * b.cols), 0.0f);
    for (int64_t r = 0; r < b1.rows; r++) memcpy(&b.v[(size_t) (r * b.cols)], &b1.v[(size_t) (r * b1.cols)], (size_t) b1.cols * 4);
    for (int64_t r = 0; r < b2.rows; r++) memcpy(&b.v[(size_t) ((b1.rows + r) * b.cols + b1.cols)], &b2.v[(size_t) (r * b2.cols)], (size_t) b2.cols * 4);
}

}  // namespace

std::vector<LoraWeight> read_lora(const llama_model * model, const std::string & path) {
    SafeTensors st = read_safetensors(path);
    if (lora_for(st) == LoraFor::dit) throw std::runtime_error(path + " is a lora for the dit, send it as dit_lora");
    rename_peft(st.header);
    const LoraStrength strength = lora_strength(st, path);
    const std::string arch   = meta(model, "general.architecture");
    const int         start  = meta_int(model, arch + ".loop.start");
    const int         length = meta_int(model, arch + ".loop.length");
    const int         depth  = meta_int(model, arch + ".loop.depth");
    // physical layers after the core sit behind every baked loop slot, the later visits reuse the first visit's weights
    auto block = [&](int physical) { return depth > 0 && physical >= start + length ? physical + length * (depth - 1) : physical; };

    std::map<int, std::map<std::string, bool>> layers;
    for (auto & [key, _] : st.header.items()) {
        if (key == "__metadata__" || key.size() < 3 || key.compare(key.size() - 2, 2, "/A")) continue;
        const std::string base   = key.substr(0, key.size() - 2);
        const size_t      slash  = base.find('/');
        std::string       module = base.substr(slash + 1);
        for (char & c : module) c = c == '/' ? '.' : c;
        layers[std::stoi(base.substr(0, slash))][module] = true;
    }
    if (layers.empty()) throw std::runtime_error(path + " has no lora weights in the trainer layout");

    std::vector<LoraWeight> out;
    for (auto & [physical, modules] : layers) {
        const std::string prefix = "blk." + std::to_string(block(physical)) + ".";
        auto              load   = [&](const std::string & module, Matrix & a, Matrix & b) {
            std::string key = std::to_string(physical) + "/" + module;
            for (char & c : key) c = c == '.' ? '/' : c;
            a = matrix(st, key + "/A");
            b = matrix(st, key + "/B");
            if (a.rows != b.cols) throw std::runtime_error(key + " has mismatched A and B");
            const float s = (float) strength.scale(a.rows);
            for (float & v : b.v) v *= s;
        };
        auto pair = [&](const std::string & first, const std::string & second, const std::string & weight) {
            const bool one = modules.count("linear_attn." + first) > 0, two = modules.count("linear_attn." + second) > 0;
            if (one != two) throw std::runtime_error("layer " + std::to_string(physical) + " needs loras on both " + first + " and " + second);
            if (!one) return;
            Matrix a1, b1, a2, b2, a, b;
            load("linear_attn." + first, a1, b1);
            load("linear_attn." + second, a2, b2);
            fuse(a1, b1, a2, b2, a, b);
            out.push_back({ prefix + weight + ".weight", std::move(a), std::move(b) });
        };
        pair("in_proj_qkv", "in_proj_z", "attn_qkv_gate");
        pair("in_proj_b", "in_proj_a", "ssm_beta_alpha");
        for (auto & [module, _] : modules) {
            if (module.rfind("linear_attn.in_proj_", 0) == 0) continue;
            auto name = NAMES.find(module);
            if (name == NAMES.end()) throw std::runtime_error("the lora targets " + module + ", which this engine cannot map");
            Matrix a, b;
            load(module, a, b);
            out.push_back({ prefix + name->second + ".weight", std::move(a), std::move(b) });
        }
    }
    fprintf(stderr, "[LM] %s: %zu lora weights, layers to blocks with loop %d+%d x%d\n", path.c_str(), out.size(), start, length, depth);
    return out;
}

namespace {

std::string write_gguf(const llama_model * model, const std::string & path) {
    const std::vector<LoraWeight> out  = read_lora(model, path);
    const std::string             arch = meta(model, "general.architecture");
    size_t bytes = 1 << 20;
    for (const LoraWeight & w : out) bytes += (w.a.v.size() + w.b.v.size()) * 2 + 2 * ggml_tensor_overhead() + 64;
    ggml_init_params ip  = { bytes, nullptr, false };
    ggml_context *   ctx = ggml_init(ip);
    gguf_context *   g   = gguf_init_empty();
    gguf_set_val_str(g, "general.architecture", arch.c_str());
    gguf_set_val_str(g, "general.type", "adapter");
    gguf_set_val_str(g, "adapter.type", "lora");
    // the scale is already in B, so llama must not divide by the (fused) rank again
    gguf_set_val_f32(g, "adapter.lora.alpha", 0.0f);
    for (const auto & [name, a, b] : out) {
        ggml_tensor *  ta = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, a.cols, a.rows);
        ggml_tensor *  tb = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, b.cols, b.rows);
        ggml_fp32_to_fp16_row(a.v.data(), (ggml_fp16_t *) ta->data, (int64_t) a.v.size());
        ggml_fp32_to_fp16_row(b.v.data(), (ggml_fp16_t *) tb->data, (int64_t) b.v.size());
        ggml_set_name(ta, (name + ".lora_a").c_str());
        ggml_set_name(tb, (name + ".lora_b").c_str());
        gguf_add_tensor(g, ta);
        gguf_add_tensor(g, tb);
    }
    std::mt19937_64   rng(std::random_device{}());
    const std::string tmp = (std::filesystem::temp_directory_path() / ("flash-lora-" + std::to_string(rng()) + ".gguf")).string();
    const bool        ok  = gguf_write_to_file(g, tmp.c_str(), false);
    gguf_free(g);
    ggml_free(ctx);
    if (!ok) throw std::runtime_error("cannot write " + tmp);
    return tmp;
}

}  // namespace

llama_adapter_lora * load_lora(llama_model * model, const std::string & path, std::string * err) {
    try {
        const bool  gguf = std::filesystem::path(path).extension() == ".gguf";
        std::string file = gguf ? path : write_gguf(model, path);
        llama_adapter_lora * adapter = llama_adapter_lora_init(model, file.c_str());
        if (!gguf) std::filesystem::remove(file);
        if (!adapter && err) *err = "llama could not load the lora " + path;
        return adapter;
    } catch (const std::exception & e) {
        if (err) *err = e.what();
        return nullptr;
    }
}

}  // namespace flash
