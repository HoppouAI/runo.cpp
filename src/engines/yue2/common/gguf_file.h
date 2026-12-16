#pragma once

#include "ggml.h"
#include "gguf.h"

#include <cstdint>
#include <string>
#include <vector>

namespace yue2 {

class GgufFile {
  public:
    GgufFile() = default;
    ~GgufFile();
    GgufFile(const GgufFile &)             = delete;
    GgufFile & operator=(const GgufFile &) = delete;

    bool open(const std::string & path, std::string * err);
    void close();
    bool is_open() const { return gguf_ != nullptr; }

    const std::string &  path() const { return path_; }
    std::string          arch() const;
    struct gguf_context * gguf() const { return gguf_; }

    const struct ggml_tensor * tensor(const std::string & name) const;
    const void *               tensor_data(const std::string & name) const;
    bool                       has_tensor(const std::string & name) const { return tensor(name) != nullptr; }
    int64_t                    n_tensors() const;
    std::string                tensor_name(int64_t index) const;

    bool                     has(const std::string & key) const;
    int64_t                  get_int(const std::string & key, int64_t fallback) const;
    double                   get_float(const std::string & key, double fallback) const;
    bool                     get_bool(const std::string & key, bool fallback) const;
    std::string              get_string(const std::string & key, const std::string & fallback = "") const;
    std::vector<int64_t>     get_int_array(const std::string & key) const;
    std::vector<float>       get_float_array(const std::string & key) const;
    std::vector<std::string> get_string_array(const std::string & key) const;

  private:
    std::string           path_;
    struct gguf_context * gguf_ = nullptr;
    struct ggml_context * meta_ = nullptr;
    const uint8_t *       map_  = nullptr;
    size_t                size_ = 0;
    size_t                data_offset_ = 0;
    void *                os_handle_a_ = nullptr;
    void *                os_handle_b_ = nullptr;
};

}  // namespace yue2
