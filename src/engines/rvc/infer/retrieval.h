#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include "nn/weights.h"

namespace rvc {

// the training takes of a voice, sorted into lists around their centroids
struct VoiceIndex {
    int dim = 0;
    int64_t total = 0;
    int nprobe = 1;
    std::vector<float> centroids;
    std::vector<int64_t> list_offsets;
    std::vector<float> vectors;
};

std::optional<VoiceIndex> load_index(const Gguf & file, int dim);
void blend_with_index(const VoiceIndex & index, std::vector<float> & feats, int frames, float rate);

}
