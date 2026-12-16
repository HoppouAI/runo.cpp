#pragma once

#include "common/gguf_file.h"
#include "ggml-backend.h"
#include "ggml.h"

#include <functional>
#include <string>
#include <vector>

namespace yue2 {

// Converts a tensor between ggml types on the host, going through f32 when needed.
bool convert_tensor_data(enum ggml_type src_type, const void * src, enum ggml_type dst_type, void * dst, int64_t rows, int64_t row_size);
std::vector<float> tensor_to_f32(const GgufFile & file, const std::string & name);

class WeightStore {
  public:
    explicit WeightStore(size_t max_tensors);
    ~WeightStore();
    WeightStore(const WeightStore &)             = delete;
    WeightStore & operator=(const WeightStore &) = delete;

    // type == GGML_TYPE_COUNT keeps the type stored in the file
    struct ggml_tensor * add(const GgufFile & file, const std::string & name, enum ggml_type type = GGML_TYPE_COUNT);
    struct ggml_tensor * add_optional(const GgufFile & file, const std::string & name, enum ggml_type type = GGML_TYPE_COUNT);
    struct ggml_tensor * add_f32(const std::string & name, const std::vector<int64_t> & ne, std::vector<float> data);
    struct ggml_tensor * add_data(const std::string & name, enum ggml_type type, const std::vector<int64_t> & ne, std::vector<uint8_t> data);

    bool   alloc(ggml_backend_t backend, std::string * err);
    size_t bytes() const;
    bool   allocated() const { return buffer_ != nullptr; }
    struct ggml_context * ctx() const { return ctx_; }
    const std::string &   last_error() const { return error_; }

  private:
    struct Pending {
        struct ggml_tensor * tensor;
        const void *         src;
        enum ggml_type       src_type;
        std::vector<uint8_t> owned;
    };

    struct ggml_context *  ctx_    = nullptr;
    ggml_backend_buffer_t  buffer_ = nullptr;
    std::vector<Pending>   pending_;
    std::string            error_;
};

}  // namespace yue2
