#pragma once

#include <cstddef>
#include <vector>

namespace rvc {

std::vector<float> rms_frames(const std::vector<float> & x, int frame_length, int hop);
std::vector<float> interpolate_linear(const std::vector<float> & x, size_t size);
void mix_rms(const std::vector<float> & source, int source_rate, std::vector<float> & target, int target_rate, float rate);

}
