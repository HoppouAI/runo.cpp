// shared vram broker, an engine short on memory asks the others to drop models they are not using
#pragma once

#include "ggml-backend.h"

#include <cstdio>
#include <functional>
#include <map>
#include <mutex>
#include <string>

namespace runo {

// frees models the engine is not using right now, never blocks on a running job, returns roughly the bytes freed
using Releaser = std::function<size_t()>;

struct MemoryBroker {
    std::mutex                      mu;
    std::map<std::string, Releaser> engines;
};

inline MemoryBroker & memory_broker() {
    static MemoryBroker b;
    return b;
}

inline void memory_register(const std::string & engine, Releaser fn) {
    auto &                      b = memory_broker();
    std::lock_guard<std::mutex> lock(b.mu);
    b.engines[engine] = std::move(fn);
}

inline void memory_unregister(const std::string & engine) {
    auto &                      b = memory_broker();
    std::lock_guard<std::mutex> lock(b.mu);
    b.engines.erase(engine);
}

// free bytes on the named device, or the first gpu when the name is empty, SIZE_MAX without a gpu
inline size_t memory_free(const std::string & device = "") {
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) continue;
        if (!device.empty() && device != ggml_backend_dev_name(dev)) continue;
        size_t free_b = 0, total_b = 0;
        ggml_backend_dev_memory(dev, &free_b, &total_b);
        return free_b;
    }
    return SIZE_MAX;
}

// asks the other engines for room one at a time until bytes are free, true when they are
inline bool memory_make_room(const std::string & engine, size_t bytes, const std::string & device = "") {
    if (memory_free(device) >= bytes) return true;
    auto &                          b = memory_broker();
    std::map<std::string, Releaser> others;
    {
        std::lock_guard<std::mutex> lock(b.mu);
        for (auto & [name, fn] : b.engines)
            if (name != engine) others[name] = fn;
    }
    for (auto & [name, fn] : others) {
        const size_t before = memory_free(device);
        const size_t freed  = fn();
        if (freed) fprintf(stderr, "[runo] %s freed %.0f MB of idle models for %s\n", name.c_str(), ((double) memory_free(device) - (double) before) / 1048576.0, engine.c_str());
        if (memory_free(device) >= bytes) return true;
    }
    return memory_free(device) >= bytes;
}

}  // namespace runo
