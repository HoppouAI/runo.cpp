#pragma once

#include <cstddef>
#include <array>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "../../hsvc/net.h"

namespace rvc {

// a gguf header, tensors are read from the file when asked for
class Gguf {
public:
    explicit Gguf(const std::string & path);
    ~Gguf();
    Gguf(const Gguf &) = delete;
    Gguf & operator=(const Gguf &) = delete;

    const std::string & path() const { return path_; }
    bool has(const std::string & key) const { return gguf_find_key(gguf_, key.c_str()) >= 0; }
    std::string str(const std::string & key, const std::string & fallback = {}) const;
    int64_t num(const std::string & key, int64_t fallback = 0) const;
    std::vector<int> ints(const std::string & key) const;

    std::vector<std::string> names() const;
    const ggml_tensor * tensor(const std::string & name) const { return ggml_get_tensor(ctx_, name.c_str()); }
    std::vector<uint8_t> read(const std::string & name) const;

private:
    std::string path_;
    gguf_context * gguf_ = nullptr;
    ggml_context * ctx_ = nullptr;
};

class WeightStore {
public:
    WeightStore(const Gguf & file, hsvc::Device & dev);
    ~WeightStore();
    WeightStore(const WeightStore &) = delete;
    WeightStore & operator=(const WeightStore &) = delete;

    bool has(const std::string & name) const { return tensors_.count(name) != 0; }
    ggml_tensor * get(const std::string & name) const;
    ggml_tensor * find(const std::string & name) const;
    std::vector<float> host(const std::string & name) const;
    size_t bytes() const { return buffer_ ? ggml_backend_buffer_get_size(buffer_) : 0; }

private:
    ggml_context * ctx_ = nullptr;
    ggml_backend_buffer_t buffer_ = nullptr;
    std::map<std::string, ggml_tensor *> tensors_;
};

}
