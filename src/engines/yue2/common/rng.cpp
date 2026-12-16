#include "common/rng.h"

#include <cmath>

namespace yue2 {

namespace {

uint64_t splitmix64(uint64_t & state) {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z          = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z          = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

uint64_t rotl(uint64_t x, int k) {
    return (x << k) | (x >> (64 - k));
}

}  // namespace

Rng::Rng(uint64_t seed) {
    uint64_t state = seed;
    for (uint64_t & word : s_) {
        word = splitmix64(state);
    }
}

uint64_t Rng::next_u64() {
    const uint64_t result = rotl(s_[1] * 5, 7) * 9;
    const uint64_t t      = s_[1] << 17;
    s_[2] ^= s_[0];
    s_[3] ^= s_[1];
    s_[1] ^= s_[2];
    s_[0] ^= s_[3];
    s_[2] ^= t;
    s_[3] = rotl(s_[3], 45);
    return result;
}

float Rng::uniform() {
    return (float) (next_u64() >> 40) * (1.0f / 16777216.0f);
}

float Rng::normal() {
    if (has_spare_) {
        has_spare_ = false;
        return spare_;
    }
    float u1 = 0.0f;
    while (u1 <= 1e-12f) {
        u1 = uniform();
    }
    float u2  = uniform();
    float mag = sqrtf(-2.0f * logf(u1));
    float ang = 6.283185307179586f * u2;
    spare_     = mag * sinf(ang);
    has_spare_ = true;
    return mag * cosf(ang);
}

void Rng::fill_normal(float * out, size_t n) {
    for (size_t i = 0; i < n; i++) {
        out[i] = normal();
    }
}

size_t Rng::categorical(const float * probabilities, size_t n) {
    double total = 0.0;
    for (size_t i = 0; i < n; i++) {
        total += probabilities[i];
    }
    if (total <= 0.0) {
        return 0;
    }
    double target = uniform() * total;
    double acc    = 0.0;
    for (size_t i = 0; i < n; i++) {
        acc += probabilities[i];
        if (target < acc) {
            return i;
        }
    }
    return n - 1;
}

}  // namespace yue2
