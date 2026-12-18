#pragma once

#include "ggml-backend.h"

#include <string>
#include <vector>

namespace yue2 {

struct BackendOptions {
    std::string device;         // "", "auto", "cpu", "Vulkan0", "CUDA0"...
    int         n_threads = 0;  // 0 = physical core count
};

struct Backend {
    ggml_backend_t gpu = nullptr;
    ggml_backend_t cpu = nullptr;

    bool           has_gpu() const { return gpu != nullptr; }
    ggml_backend_t main() const { return gpu ? gpu : cpu; }
    std::string    name() const { return ggml_backend_name(main()); }
};

struct DeviceInfo {
    std::string name;
    std::string description;
    std::string type;
    size_t      memory_free  = 0;
    size_t      memory_total = 0;
};

bool                    backend_init(const BackendOptions & options, std::string * err);
bool                    backend_ready();
const Backend &         backend();
void                    backend_shutdown();
std::vector<DeviceInfo> backend_devices();
int                     backend_n_threads();
ggml_backend_sched_t    backend_new_sched(int max_nodes);
void                    backend_memory(size_t * free_bytes, size_t * total_bytes);
bool                    backend_init_helper(const std::string & device, std::string * err);
bool                    backend_has_helper();
std::string             backend_helper_device();

// while alive backend() is the helper card on this thread, does nothing without one
class HelperScope {
  public:
    explicit HelperScope(bool on = true);
    ~HelperScope();
    HelperScope(const HelperScope &)             = delete;
    HelperScope & operator=(const HelperScope &) = delete;

  private:
    const Backend * prev_ = nullptr;
};

}  // namespace yue2
