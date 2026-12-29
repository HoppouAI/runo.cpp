#pragma once

#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

#include "models/voice_config.h"
#include "nn/graph.h"
#include "nn/weights.h"

namespace rvc {

struct SynthInput {
    int frames = 0;
    std::vector<float> phone;
    std::vector<int32_t> pitch;
    std::vector<float> pitchf;
    int speaker = 0;
};

struct SynthNoise {
    bool enabled = true;
    uint64_t seed = 0;
    float scale = 0.66666f;
};

class Synthesizer {
public:
    Synthesizer(const Gguf & file, Device & dev);

    const VoiceConfig & config() const { return cfg_; }
    size_t bytes() const { return weights_.bytes(); }

    std::vector<float> infer(const SynthInput & in, const SynthNoise & noise = {});

private:
    struct Shared {
        ggml_tensor * g;
        ggml_tensor * flip;
    };
    Shared shared(GraphRun & run, int speaker);
    std::vector<float> harmonic(const std::vector<float> & pitchf, std::mt19937_64 * rng) const;
    ggml_tensor * vocoder(GraphRun & run, ggml_tensor * z, ggml_tensor * har, ggml_tensor * g, std::mt19937_64 * rng);
    std::vector<float> decode_windows(const std::vector<float> & z, int frames, const std::vector<float> & har, int speaker, std::mt19937_64 * rng);
    void check(const SynthInput & in) const;

    VoiceConfig cfg_;
    Device & dev_;
    WeightStore weights_;
    enum class Vocoder { hifigan, mrf, refinegan } vocoder_ = Vocoder::hifigan;
    std::vector<float> har_w_{1.0f};
    float har_b_ = 0.0f;
};

}
