#pragma once

#include <cstdint>
#include <vector>

namespace rvc {

void shift_pitch(std::vector<float> & f0, float semitones);
std::vector<int32_t> coarse_pitch(const std::vector<float> & f0);

}
