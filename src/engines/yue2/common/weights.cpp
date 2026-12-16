#include "common/weights.h"

#include "common/log.h"

#include <cstring>

namespace yue2 {

bool convert_tensor_data(enum ggml_type src_type, const void * src, enum ggml_type dst_type, void * dst, int64_t rows, int64_t row_size) {
    int64_t n = rows * row_size;
    if (src_type == dst_type) {
        memcpy(dst, src, ggml_row_size(src_type, row_size) * (size_t) rows);
        return true;
    }
    std::vector<float> f32;
    const float *      as_f32 = nullptr;
    if (src_type == GGML_TYPE_F32) {
        as_f32 = (const float *) src;
    } else {
        const struct ggml_type_traits * traits = ggml_get_type_traits(src_type);
        if (!traits || !traits->to_float) {
            return false;
        }
        f32.resize((size_t) n);
        traits->to_float(src, f32.data(), n);
        as_f32 = f32.data();
    }
    if (dst_type == GGML_TYPE_F32) {
        memcpy(dst, as_f32, (size_t) n * sizeof(float));
        return true;
    }
    if (ggml_quantize_requires_imatrix(dst_type)) {
        return false;
    }
    ggml_quantize_chunk(dst_type, as_f32, dst, 0, rows, row_size, nullptr);
    return true;
}

std::vector<float> tensor_to_f32(const GgufFile & file, const std::string & name) {
    std::vector<float>         out;
    const struct ggml_tensor * meta = file.tensor(name);
    const void *               data = file.tensor_data(name);
    if (!meta || !data) {
        return out;
    }
    int64_t n = ggml_nelements(meta);
    out.resize((size_t) n);
    if (!convert_tensor_data(meta->type, data, GGML_TYPE_F32, out.data(), n / meta->ne[0], meta->ne[0])) {
        out.clear();
    }
    return out;
}

WeightStore::WeightStore(size_t max_tensors) {
    struct ggml_init_params params = { ggml_tensor_overhead() * max_tensors, nullptr, true };
    ctx_                           = ggml_init(params);
}

WeightStore::~WeightStore() {
    if (buffer_) {
        ggml_backend_buffer_free(buffer_);
    }
    if (ctx_) {
        ggml_free(ctx_);
    }
}

struct ggml_tensor * WeightStore::add_optional(const GgufFile & file, const std::string & name, enum ggml_type type) {
    const struct ggml_tensor * meta = file.tensor(name);
    if (!meta) {
        return nullptr;
    }
    enum ggml_type dst_type = type == GGML_TYPE_COUNT ? meta->type : type;
    if (ggml_is_quantized(dst_type) && meta->ne[0] % ggml_blck_size(dst_type) != 0) {
        dst_type = meta->type;
    }
    struct ggml_tensor * t = ggml_new_tensor(ctx_, dst_type, ggml_n_dims(meta), meta->ne);
    ggml_set_name(t, name.c_str());
    pending_.push_back({ t, file.tensor_data(name), meta->type, {} });
    return t;
}

struct ggml_tensor * WeightStore::add(const GgufFile & file, const std::string & name, enum ggml_type type) {
    struct ggml_tensor * t = add_optional(file, name, type);
    if (!t) {
        error_ = "missing tensor " + name + " in " + file.path();
        LOG_ERROR("%s", error_.c_str());
    }
    return t;
}

struct ggml_tensor * WeightStore::add_f32(const std::string & name, const std::vector<int64_t> & ne, std::vector<float> data) {
    std::vector<uint8_t> bytes(data.size() * sizeof(float));
    memcpy(bytes.data(), data.data(), bytes.size());
    return add_data(name, GGML_TYPE_F32, ne, std::move(bytes));
}

struct ggml_tensor * WeightStore::add_data(const std::string & name, enum ggml_type type, const std::vector<int64_t> & ne, std::vector<uint8_t> data) {
    struct ggml_tensor * t = ggml_new_tensor(ctx_, type, (int) ne.size(), ne.data());
    ggml_set_name(t, name.c_str());
    if (ggml_nbytes(t) != data.size()) {
        error_ = "tensor " + name + " data size mismatch";
        LOG_ERROR("%s", error_.c_str());
        return nullptr;
    }
    Pending p{ t, nullptr, type, std::move(data) };
    p.src = p.owned.data();
    pending_.push_back(std::move(p));
    return t;
}

bool WeightStore::alloc(ggml_backend_t backend, std::string * err) {
    if (!error_.empty()) {
        if (err) *err = error_;
        return false;
    }
    buffer_ = ggml_backend_alloc_ctx_tensors(ctx_, backend);
    if (!buffer_) {
        if (err) *err = "failed to allocate weight buffer on " + std::string(ggml_backend_name(backend));
        return false;
    }
    ggml_backend_buffer_set_usage(buffer_, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    std::vector<uint8_t> staging;
    for (Pending & p : pending_) {
        struct ggml_tensor * t = p.tensor;
        if (p.src_type == t->type) {
            ggml_backend_tensor_set(t, p.src, 0, ggml_nbytes(t));
        } else {
            staging.resize(ggml_nbytes(t));
            int64_t rows = ggml_nelements(t) / t->ne[0];
            if (!convert_tensor_data(p.src_type, p.src, t->type, staging.data(), rows, t->ne[0])) {
                if (err) *err = std::string("cannot convert tensor ") + ggml_get_name(t) + " to " + ggml_type_name(t->type);
                return false;
            }
            ggml_backend_tensor_set(t, staging.data(), 0, staging.size());
        }
        p.owned.clear();
        p.owned.shrink_to_fit();
    }
    LOG_INFO("weights: %zu tensors, %.1f MiB on %s", pending_.size(), (double) bytes() / (1024.0 * 1024.0), ggml_backend_name(backend));
    return true;
}

size_t WeightStore::bytes() const {
    return buffer_ ? ggml_backend_buffer_get_size(buffer_) : 0;
}

}  // namespace yue2
