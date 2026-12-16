#pragma once
// engines share one process, so a model that cannot load or allocate fails its job instead of exiting
#include <stdexcept>

namespace runo {

[[noreturn]] inline void fatal() {
    throw std::runtime_error("the engine hit a fatal error (out of memory or a model failed to load), see the log");
}

}  // namespace runo
