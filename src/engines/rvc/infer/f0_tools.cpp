#include "infer/f0_tools.h"

#include <algorithm>
#include <cmath>

namespace rvc {

void shift_pitch(std::vector<float> & f0, float semitones) {
    if (semitones == 0) return;
    float k = static_cast<float>(std::pow(2.0, semitones / 12.0));
    for (auto & v : f0) v *= k;
}

std::vector<int32_t> coarse_pitch(const std::vector<float> & f0) {
    const double mel_min = 1127 * std::log(1 + 50.0 / 700), mel_max = 1127 * std::log(1 + 1100.0 / 700);
    std::vector<int32_t> out(f0.size());
    for (size_t i = 0; i < f0.size(); ++i) {
        double mel = 1127 * std::log(1 + f0[i] / 700.0);
        if (mel > 0) mel = (mel - mel_min) * 254 / (mel_max - mel_min) + 1;
        mel = std::clamp(mel, 1.0, 255.0);
        out[i] = static_cast<int32_t>(std::nearbyint(mel));
    }
    return out;
}

}
