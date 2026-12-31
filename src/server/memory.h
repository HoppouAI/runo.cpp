// shared vram broker, an engine short on memory asks the others to drop models they are not using
#pragma once

#include "ggml-backend.h"

#include <chrono>
#include <cstdio>
#include <functional>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

namespace runo {

// frees models the engine is not using right now, never blocks on a running job, returns roughly the bytes freed
using Releaser = std::function<size_t()>;
// true while the engine runs a job, must not block either
using Busy = std::function<bool()>;

struct MemoryBroker {
    std::mutex                      mu;
    std::map<std::string, Releaser> engines;
    std::map<std::string, Busy>     busy;
    std::set<std::string>           waiting;
    // which cards an engine works on, one that never said counts as on all of them
    std::map<std::string, std::set<std::string>> cards;
};

inline MemoryBroker & memory_broker() {
    static MemoryBroker b;
    return b;
}

inline void memory_register(const std::string & engine, Releaser fn, Busy busy = {}) {
    auto &                      b = memory_broker();
    std::lock_guard<std::mutex> lock(b.mu);
    b.engines[engine] = std::move(fn);
    if (busy) b.busy[engine] = std::move(busy);
}

inline void memory_unregister(const std::string & engine) {
    auto &                      b = memory_broker();
    std::lock_guard<std::mutex> lock(b.mu);
    b.engines.erase(engine);
    b.busy.erase(engine);
}

inline void memory_cards(const std::string & engine, std::set<std::string> devices) {
    auto &                      b = memory_broker();
    std::lock_guard<std::mutex> lock(b.mu);
    b.cards[engine] = std::move(devices);
}

// true while any other engine runs a job on that card
inline bool memory_card_busy(const std::string & engine, const std::string & device) {
    auto &            b = memory_broker();
    std::vector<Busy> checks;
    {
        std::lock_guard<std::mutex> lock(b.mu);
        for (auto & [name, fn] : b.busy) {
            const auto on = b.cards.find(name);
            if (name != engine && (on == b.cards.end() || on->second.count(device))) checks.push_back(fn);
        }
    }
    for (auto & fn : checks)
        if (fn()) return true;
    return false;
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

// asks the other engines for room one at a time until bytes are free, with wait_seconds it also waits out busy engines
inline bool memory_make_room(const std::string & engine, size_t bytes, const std::string & device = "", double wait_seconds = 0) {
    if (memory_free(device) >= bytes) return true;
    auto &     b       = memory_broker();
    const auto started = std::chrono::steady_clock::now();
    bool       told    = false;
    {
        std::lock_guard<std::mutex> lock(b.mu);
        b.waiting.insert(engine);
    }
    bool ok = false;
    for (;;) {
        std::map<std::string, Releaser> others;
        std::map<std::string, Busy>     checks;
        {
            std::lock_guard<std::mutex> lock(b.mu);
            for (auto & [name, fn] : b.engines)
                if (name != engine) others[name] = fn;
            // an engine that is itself waiting for room never counts, or two of them would wait on each other
            for (auto & [name, fn] : b.busy)
                if (name != engine && !b.waiting.count(name)) checks[name] = fn;
        }
        for (auto & [name, fn] : others) {
            const size_t before = memory_free(device);
            const size_t freed  = fn();
            if (freed) fprintf(stderr, "[runo] %s freed %.0f MB of idle models for %s\n", name.c_str(), ((double) memory_free(device) - (double) before) / 1048576.0, engine.c_str());
            if (memory_free(device) >= bytes) break;
        }
        ok = memory_free(device) >= bytes;
        if (ok || wait_seconds <= 0) break;
        std::vector<std::string> working;
        for (auto & [name, fn] : checks)
            if (fn()) working.push_back(name);
        if (working.empty() || std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count() > wait_seconds) break;
        if (!told) {
            std::string names;
            for (auto & n : working) names += (names.empty() ? "" : ", ") + n;
            fprintf(stderr, "[runo] %s waits for %s to finish, %.0f MB free and it needs %.0f MB\n", engine.c_str(), names.c_str(), (double) memory_free(device) / 1048576.0,
                    (double) bytes / 1048576.0);
            told = true;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
    }
    if (told) fprintf(stderr, "[runo] %s done waiting, %.0f MB free\n", engine.c_str(), (double) memory_free(device) / 1048576.0);
    {
        std::lock_guard<std::mutex> lock(b.mu);
        b.waiting.erase(engine);
    }
    return ok;
}

}  // namespace runo
