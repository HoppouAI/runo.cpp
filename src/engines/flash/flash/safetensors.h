#pragma once
// reads lora safetensors, shared by the lm and dit lora loaders

#include <ggml.h>
#include <nlohmann/json.hpp>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace flash {

struct Matrix {
    int64_t            rows = 0, cols = 0;
    std::vector<float> v;
};

struct SafeTensors {
    nlohmann::json    header;
    std::vector<char> data;
};

inline SafeTensors read_safetensors(const std::string & path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path);
    uint64_t length = 0;
    in.read((char *) &length, 8);
    if (!in || length == 0 || length > (64u << 20)) throw std::runtime_error(path + " is not a safetensors file");
    std::string head(length, '\0');
    in.read(&head[0], (std::streamsize) length);
    SafeTensors st;
    st.header = nlohmann::json::parse(head, nullptr, false);
    if (st.header.is_discarded() || !st.header.is_object()) throw std::runtime_error(path + " has a broken header");
    const auto start = in.tellg();
    in.seekg(0, std::ios::end);
    st.data.resize((size_t) (in.tellg() - start));
    in.seekg(start);
    in.read(st.data.data(), (std::streamsize) st.data.size());
    return st;
}

// scalars read as 1x1 and a conv with a kernel of 1 reads as the matrix it is
inline Matrix matrix(const SafeTensors & st, const std::string & name) {
    if (!st.header.contains(name)) throw std::runtime_error("the lora has no " + name);
    const nlohmann::json & info  = st.header[name];
    auto                   shape = info["shape"].get<std::vector<int64_t>>();
    const auto             at    = info["data_offsets"].get<std::vector<size_t>>();
    const auto             dtype = info["dtype"].get<std::string>();
    while (shape.size() > 2 && shape.back() == 1) shape.pop_back();
    while (shape.size() < 2) shape.push_back(1);
    if (shape.size() != 2 || shape[0] <= 0 || shape[1] <= 0) throw std::runtime_error(name + " is not a matrix");
    if (at.size() != 2 || at[0] > at[1] || at[1] > st.data.size()) throw std::runtime_error(name + " runs past the end of the file");
    Matrix m;
    m.rows = shape[0];
    m.cols = shape[1];
    m.v.resize((size_t) (m.rows * m.cols));
    const char * src  = st.data.data() + at[0];
    const size_t n    = m.v.size();
    const size_t size = at[1] - at[0];
    if (dtype == "F32" && size == n * 4) memcpy(m.v.data(), src, size);
    else if (dtype == "F16" && size == n * 2) ggml_fp16_to_fp32_row((const ggml_fp16_t *) src, m.v.data(), (int64_t) n);
    else if (dtype == "BF16" && size == n * 2) ggml_bf16_to_fp32_row((const ggml_bf16_t *) src, m.v.data(), (int64_t) n);
    else throw std::runtime_error(name + " has an unsupported type " + dtype);
    return m;
}

struct LoraStrength {
    double rank = 0, alpha = 0;  // 0 means the file does not say
    double scale(int64_t rows) const {
        const double r = rank > 0 ? rank : (double) rows;
        return (alpha > 0 ? alpha : r) / r;
    }
};

// our trainer keeps rank and alpha in the metadata, peft in adapter_config.json next to its adapter_model.safetensors
inline LoraStrength lora_strength(const SafeTensors & st, const std::string & path) {
    LoraStrength s;
    if (st.header.contains("__metadata__")) {
        const nlohmann::json & m = st.header["__metadata__"];
        if (m.contains("rank")) s.rank = std::stod(m["rank"].get<std::string>());
        if (m.contains("alpha")) s.alpha = std::stod(m["alpha"].get<std::string>());
    }
    const std::filesystem::path file(path);
    if (s.alpha > 0 || file.filename() != "adapter_model.safetensors") return s;
    std::ifstream  in(file.parent_path() / "adapter_config.json");
    nlohmann::json config = in ? nlohmann::json::parse(in, nullptr, false) : nlohmann::json();
    if (!config.is_object() || !config.contains("r") || !config["r"].is_number() || !config.contains("lora_alpha") || !config["lora_alpha"].is_number()) return s;
    s.rank  = config["r"].get<double>();
    s.alpha = config["lora_alpha"].get<double>();
    if (config.contains("use_rslora") && config["use_rslora"].is_boolean() && config["use_rslora"].get<bool>()) s.alpha *= std::sqrt(s.rank);
    return s;
}

enum class LoraFor { unknown, lm, dit };

// the lm and the dit have the same layers in the same sizes, so a file with plain layer names stays unknown
inline LoraFor lora_for(const SafeTensors & st) {
    if (st.header.contains("__metadata__")) {
        const nlohmann::json & m      = st.header["__metadata__"];
        const std::string      target = m.value("target", std::string()), base = m.value("base", std::string());
        if (target == "dit") return LoraFor::dit;
        if (target == "lm" || (base.size() > 3 && base.compare(base.size() - 3, 3, " lm") == 0)) return LoraFor::lm;
    }
    for (auto & [key, _] : st.header.items()) {
        for (const char * part : { "transformer.layers.", "prompt_encoder.", "lyrics_encoder.", "flow_head", "t_embed.", "proj_in.", "ace_music_token_proj" })
            if (key.find(part) != std::string::npos) return LoraFor::dit;
        if (key.find("language_model.layers.") != std::string::npos) return LoraFor::lm;
    }
    return LoraFor::unknown;
}

}  // namespace flash
