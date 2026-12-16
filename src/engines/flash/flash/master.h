#pragma once

#include <vector>

namespace flash {

// port of acemusic/audio_output.py: one gain to -16 LUFS, then the 4x oversampled soft knee
double track_gain(const std::vector<float> & interleaved);
void   soft_clip(std::vector<float> & interleaved, float gain);

}  // namespace flash
