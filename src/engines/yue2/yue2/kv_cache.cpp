#include "yue2/kv_cache.h"

#include "common/backend.h"
#include "common/log.h"

#include <vector>

namespace yue2 {

KvCache::~KvCache() {
    free();
}

void KvCache::free() {
    if (buffer_) {
        ggml_backend_buffer_free(buffer_);
        buffer_ = nullptr;
    }
    if (ctx_) {
        ggml_free(ctx_);
        ctx_ = nullptr;
    }
    k_.clear();
    v_.clear();
    size_  = 0;
    n_used = 0;
}

bool KvCache::init(const MotHparams & hp, int size, enum ggml_type type, std::string * err) {
    free();
    size_ = size;
    type_ = type;
    struct ggml_init_params params = { ggml_tensor_overhead() * (size_t) hp.n_layer * 2, nullptr, true };
    ctx_                           = ggml_init(params);
    for (int i = 0; i < hp.n_layer; i++) {
        struct ggml_tensor * k = ggml_new_tensor_2d(ctx_, type, hp.n_embd_kv(), size);
        struct ggml_tensor * v = ggml_new_tensor_2d(ctx_, type, hp.n_embd_kv(), size);
        ggml_format_name(k, "cache_k_%d", i);
        ggml_format_name(v, "cache_v_%d", i);
        k_.push_back(k);
        v_.push_back(v);
    }
    buffer_ = ggml_backend_alloc_ctx_tensors(ctx_, backend().main());
    if (!buffer_) {
        if (err) *err = "failed to allocate the KV cache (" + std::to_string(size) + " slots)";
        free();
        return false;
    }
    ggml_backend_buffer_clear(buffer_, 0);
    LOG_INFO("kv cache: %d slots, %.1f MiB (%s)", size, (double) bytes() / (1024.0 * 1024.0), ggml_type_name(type));
    return true;
}

size_t KvCache::bytes() const {
    return buffer_ ? ggml_backend_buffer_get_size(buffer_) : 0;
}

bool KvCache::grow(const MotHparams & hp, int size, std::string * err) {
    if (size <= size_) {
        return true;
    }
    if (!buffer_) {
        return init(hp, size, type_, err);
    }
    KvCache fresh;
    if (!fresh.init(hp, size, type_, err)) {
        return false;
    }
    if (n_used > 0 && !fresh.copy_prefix_from(*this, n_used)) {
        if (err) *err = "failed to copy the KV cache while growing it";
        return false;
    }
    fresh.n_used = n_used;
    std::swap(k_, fresh.k_);
    std::swap(v_, fresh.v_);
    std::swap(ctx_, fresh.ctx_);
    std::swap(buffer_, fresh.buffer_);
    std::swap(size_, fresh.size_);
    return true;
}

bool KvCache::copy_prefix_from(const KvCache & other, int n) {
    if (other.n_layer() != n_layer() || other.type() != type_ || n > size_ || n > other.size()) {
        return false;
    }
    std::vector<uint8_t> staging;
    for (int i = 0; i < n_layer(); i++) {
        for (int which = 0; which < 2; which++) {
            struct ggml_tensor * src = which ? other.v(i) : other.k(i);
            struct ggml_tensor * dst = which ? v(i) : k(i);
            size_t               bytes = (size_t) n * src->nb[1];
            staging.resize(bytes);
            ggml_backend_tensor_get(src, staging.data(), 0, bytes);
            ggml_backend_tensor_set(dst, staging.data(), 0, bytes);
        }
    }
    n_used = n;
    return true;
}

}  // namespace yue2
