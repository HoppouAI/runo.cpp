#include "nn/weights.h"

#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>

namespace rvc {
namespace {

struct HostTensor {
    std::array<int64_t, 4> ne{1, 1, 1, 1};
    std::vector<float> data;
};

bool ends_with(const std::string & s, const std::string & end) { return s.size() >= end.size() && s.compare(s.size() - end.size(), end.size(), end) == 0; }

HostTensor load(const Gguf & file, const std::string & name) {
    const ggml_tensor * t = file.tensor(name);
    HostTensor h;
    for (int d = 0; d < 4; ++d) h.ne[d] = t->ne[d];
    h.data.resize(ggml_nelements(t));
    const auto raw = file.read(name);
    if (t->type == GGML_TYPE_F32) {
        std::memcpy(h.data.data(), raw.data(), raw.size());
    } else if (t->type == GGML_TYPE_F16) {
        ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t *>(raw.data()), h.data.data(), static_cast<int64_t>(h.data.size()));
    } else {
        throw std::runtime_error("the voice has a tensor that is not f16 or f32: " + name);
    }
    return h;
}

void fold_weight_norm(std::map<std::string, HostTensor> & tensors) {
    std::vector<std::string> bases;
    for (auto & [name, t] : tensors) {
        if (ends_with(name, ".weight_g")) bases.push_back(name.substr(0, name.size() - 2));
    }
    for (auto & base : bases) {
        auto g = tensors.find(base + "_g"), v = tensors.find(base + "_v");
        if (v == tensors.end()) throw std::runtime_error("the voice has no tensor " + base + "_v");
        const auto & gt = g->second;
        const auto & vt = v->second;
        std::array<int64_t, 4> stride{};
        int64_t s = 1;
        for (int d = 0; d < 4; ++d) {
            if (gt.ne[d] != 1 && gt.ne[d] != vt.ne[d]) throw std::runtime_error("the voice has a wrong shape in " + base);
            stride[d] = gt.ne[d] > 1 ? s : 0;
            s *= gt.ne[d];
        }
        std::vector<double> sum(gt.data.size(), 0.0);
        auto each = [&](auto fn) {
            size_t at = 0;
            for (int64_t d = 0; d < vt.ne[3]; ++d)
                for (int64_t c = 0; c < vt.ne[2]; ++c)
                    for (int64_t b = 0; b < vt.ne[1]; ++b)
                        for (int64_t a = 0; a < vt.ne[0]; ++a, ++at) fn(at, a * stride[0] + b * stride[1] + c * stride[2] + d * stride[3]);
        };
        each([&](size_t at, int64_t group) { sum[group] += static_cast<double>(vt.data[at]) * vt.data[at]; });
        HostTensor w;
        w.ne = vt.ne;
        w.data.resize(vt.data.size());
        each([&](size_t at, int64_t group) { w.data[at] = sum[group] > 0 ? static_cast<float>(gt.data[group] * vt.data[at] / std::sqrt(sum[group])) : 0.0f; });
        tensors.erase(g);
        tensors.erase(v);
        tensors[base] = std::move(w);
    }
}

}

Gguf::Gguf(const std::string & path) : path_(path) {
    gguf_init_params params{true, &ctx_};
    gguf_ = gguf_init_from_file(path.c_str(), params);
    if (!gguf_) throw std::runtime_error("cannot read " + path);
}

Gguf::~Gguf() {
    gguf_free(gguf_);
    ggml_free(ctx_);
}

std::string Gguf::str(const std::string & key, const std::string & fallback) const {
    auto id = gguf_find_key(gguf_, key.c_str());
    return id < 0 || gguf_get_kv_type(gguf_, id) != GGUF_TYPE_STRING ? fallback : gguf_get_val_str(gguf_, id);
}

int64_t Gguf::num(const std::string & key, int64_t fallback) const {
    auto id = gguf_find_key(gguf_, key.c_str());
    if (id < 0) return fallback;
    switch (gguf_get_kv_type(gguf_, id)) {
        case GGUF_TYPE_UINT32: return gguf_get_val_u32(gguf_, id);
        case GGUF_TYPE_INT32: return gguf_get_val_i32(gguf_, id);
        case GGUF_TYPE_UINT64: return static_cast<int64_t>(gguf_get_val_u64(gguf_, id));
        case GGUF_TYPE_INT64: return gguf_get_val_i64(gguf_, id);
        case GGUF_TYPE_BOOL: return gguf_get_val_bool(gguf_, id);
        default: return fallback;
    }
}

std::vector<int> Gguf::ints(const std::string & key) const {
    auto id = gguf_find_key(gguf_, key.c_str());
    if (id < 0 || gguf_get_kv_type(gguf_, id) != GGUF_TYPE_ARRAY) return {};
    const auto type = gguf_get_arr_type(gguf_, id);
    if (type != GGUF_TYPE_INT32 && type != GGUF_TYPE_UINT32) return {};
    auto data = static_cast<const int32_t *>(gguf_get_arr_data(gguf_, id));
    return {data, data + gguf_get_arr_n(gguf_, id)};
}

std::vector<std::string> Gguf::names() const {
    std::vector<std::string> out;
    for (int64_t i = 0; i < gguf_get_n_tensors(gguf_); ++i) out.push_back(gguf_get_tensor_name(gguf_, i));
    return out;
}

std::vector<uint8_t> Gguf::read(const std::string & name) const {
    const auto id = gguf_find_tensor(gguf_, name.c_str());
    if (id < 0) throw std::runtime_error("the voice has no tensor " + name);
    const auto at = gguf_get_data_offset(gguf_) + gguf_get_tensor_offset(gguf_, id);
    const size_t size = ggml_nbytes(tensor(name));
#ifdef _WIN32
    std::ifstream in(std::filesystem::u8path(path_), std::ios::binary | std::ios::ate);
#else
    std::ifstream in(path_, std::ios::binary | std::ios::ate);
#endif
    if (!in || static_cast<uint64_t>(in.tellg()) < at + size) throw std::runtime_error(path_ + " is cut short");
    std::vector<uint8_t> out(size);
    in.seekg(static_cast<std::streamoff>(at));
    in.read(reinterpret_cast<char *>(out.data()), static_cast<std::streamsize>(size));
    if (!in) throw std::runtime_error(path_ + " is cut short");
    return out;
}

WeightStore::WeightStore(const Gguf & file, hsvc::Device & dev) {
    std::map<std::string, HostTensor> host;
    for (const auto & name : file.names()) {
        if (name.rfind("index.", 0) != 0) host.emplace(name, load(file, name));
    }
    fold_weight_norm(host);
    if (host.empty()) throw std::runtime_error(file.path() + " has no weights");

    ggml_init_params params{ggml_tensor_overhead() * (host.size() + 1), nullptr, true};
    ctx_ = ggml_init(params);
    for (auto & [name, h] : host) {
        ggml_tensor * t = ggml_new_tensor_4d(ctx_, GGML_TYPE_F32, h.ne[0], h.ne[1], h.ne[2], h.ne[3]);
        ggml_set_name(t, name.c_str());
        tensors_[name] = t;
    }
    buffer_ = ggml_backend_alloc_ctx_tensors(ctx_, dev.gpu);
    if (!buffer_) {
        ggml_free(ctx_);
        throw std::runtime_error("out of memory loading " + file.path());
    }
    ggml_backend_buffer_set_usage(buffer_, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    for (auto & [name, h] : host) ggml_backend_tensor_set(tensors_[name], h.data.data(), 0, h.data.size() * sizeof(float));
}

WeightStore::~WeightStore() {
    if (buffer_) ggml_backend_buffer_free(buffer_);
    if (ctx_) ggml_free(ctx_);
}

ggml_tensor * WeightStore::find(const std::string & name) const {
    auto it = tensors_.find(name);
    return it == tensors_.end() ? nullptr : it->second;
}

ggml_tensor * WeightStore::get(const std::string & name) const {
    auto t = find(name);
    if (!t) throw std::runtime_error("the voice has no tensor " + name);
    return t;
}

std::vector<float> WeightStore::host(const std::string & name) const { return hsvc::Graph::read(get(name)); }

}
