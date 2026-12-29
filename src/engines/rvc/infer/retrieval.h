#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "nn/weights.h"

namespace rvc {

// a copy of the takes on the device, with half their squared length next to them
struct CardIndex {
    CardIndex(hsvc::Device & dev, const std::vector<float> & vectors, int dim);
    ~CardIndex();
    CardIndex(const CardIndex &) = delete;
    CardIndex & operator=(const CardIndex &) = delete;
    size_t bytes() const { return buffer ? ggml_backend_buffer_get_size(buffer) : 0; }

    ggml_context * ctx = nullptr;
    ggml_backend_buffer_t buffer = nullptr;
    std::vector<std::pair<ggml_tensor *, ggml_tensor *>> blocks;
};

// the training takes of a voice, sorted into lists around their centroids
struct VoiceIndex {
    int dim = 0;
    int64_t total = 0;
    int nprobe = 1;
    std::vector<float> centroids;
    std::vector<int64_t> list_offsets;
    std::vector<float> vectors;
    std::unique_ptr<CardIndex> card;
};

std::optional<VoiceIndex> load_index(const Gguf & file, int dim, hsvc::Device & dev);
void blend_with_index(hsvc::Device & dev, const VoiceIndex & index, std::vector<float> & feats, int frames, float rate);

}
