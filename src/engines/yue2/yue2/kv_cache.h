#pragma once

#include "ggml-backend.h"
#include "ggml.h"
#include "yue2/model.h"

#include <string>
#include <vector>

namespace yue2 {

// Per layer K and V slots, [n_embd_kv, size] each, living on the compute backend.
class KvCache {
  public:
    KvCache() = default;
    ~KvCache();
    KvCache(const KvCache &)             = delete;
    KvCache & operator=(const KvCache &) = delete;

    bool init(const MotHparams & hp, int size, enum ggml_type type, std::string * err);
    bool grow(const MotHparams & hp, int size, std::string * err);  // keeps the used slots
    void free();

    struct ggml_tensor * k(int layer) const { return k_[(size_t) layer]; }
    struct ggml_tensor * v(int layer) const { return v_[(size_t) layer]; }
    int                  size() const { return size_; }
    int                  n_layer() const { return (int) k_.size(); }
    enum ggml_type       type() const { return type_; }
    size_t               bytes() const;

    // number of slots holding valid history
    int  n_used = 0;
    void clear() { n_used = 0; }

    // copies slots [0, n) of every layer from another cache with identical geometry
    bool copy_prefix_from(const KvCache & other, int n);

  private:
    std::vector<struct ggml_tensor *> k_;
    std::vector<struct ggml_tensor *> v_;
    struct ggml_context *             ctx_    = nullptr;
    ggml_backend_buffer_t             buffer_ = nullptr;
    int                               size_   = 0;
    enum ggml_type                    type_   = GGML_TYPE_F16;
};

}  // namespace yue2
