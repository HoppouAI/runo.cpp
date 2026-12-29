#include "audio/envelope.h"

#include <algorithm>
#include <cmath>

namespace rvc {

std::vector<float> rms_frames(const std::vector<float> & x, int frame_length, int hop) {
    const int64_t half = frame_length / 2, n = static_cast<int64_t>(x.size());
    const int64_t frames = 1 + (n + 2 * half - frame_length) / hop;
    std::vector<float> out(std::max<int64_t>(frames, 0));
    for (int64_t f = 0; f < frames; ++f) {
        double acc = 0;
        int64_t start = f * hop - half;
        for (int64_t i = std::max<int64_t>(start, 0); i < std::min(start + frame_length, n); ++i) acc += static_cast<double>(x[i]) * x[i];
        out[f] = static_cast<float>(std::sqrt(acc / frame_length));
    }
    return out;
}

std::vector<float> interpolate_linear(const std::vector<float> & x, size_t size) {
    std::vector<float> out(size);
    if (x.empty()) return out;
    double scale = static_cast<double>(x.size()) / size;
    for (size_t i = 0; i < size; ++i) {
        double src = std::max(0.0, (i + 0.5) * scale - 0.5);
        size_t i0 = std::min(static_cast<size_t>(src), x.size() - 1);
        size_t i1 = std::min(i0 + 1, x.size() - 1);
        double l = src - i0;
        out[i] = static_cast<float>(x[i0] * (1 - l) + x[i1] * l);
    }
    return out;
}

void mix_rms(const std::vector<float> & source, int source_rate, std::vector<float> & target, int target_rate, float rate) {
    auto r1 = interpolate_linear(rms_frames(source, source_rate / 2 * 2, source_rate / 2), target.size());
    auto r2 = interpolate_linear(rms_frames(target, target_rate / 2 * 2, target_rate / 2), target.size());
    for (size_t i = 0; i < target.size(); ++i) {
        float a = std::max(r2[i], 1e-6f);
        target[i] *= std::pow(r1[i], 1 - rate) * std::pow(a, rate - 1);
    }
}

}
