#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace yue2 {

// xoshiro256** seeded through splitmix64; deterministic on every platform.
class Rng {
  public:
    explicit Rng(uint64_t seed);

    uint64_t next_u64();
    float    uniform();                  // [0, 1)
    float    normal();                   // standard normal via Box-Muller
    void     fill_normal(float * out, size_t n);
    size_t   categorical(const float * probabilities, size_t n);  // probabilities need not be normalised

  private:
    uint64_t s_[4];
    bool     has_spare_ = false;
    float    spare_     = 0.0f;
};

}  // namespace yue2
