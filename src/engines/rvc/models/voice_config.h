#pragma once

#include <string>
#include <vector>

#include "nn/weights.h"

namespace rvc {

struct VoiceConfig {
    int sample_rate = 40000;
    int inter_channels = 192;
    int hidden_channels = 192;
    int filter_channels = 768;
    int n_heads = 2;
    int n_layers = 6;
    int kernel_size = 3;
    int window_size = 10;
    int gin_channels = 256;
    int spk_embed_dim = 109;
    int upsample_initial_channel = 512;
    std::vector<int> resblock_kernel_sizes{3, 7, 11};
    std::vector<std::vector<int>> resblock_dilations{{1, 3, 5}, {1, 3, 5}, {1, 3, 5}};
    std::vector<int> upsample_rates{10, 10, 2, 2};
    std::vector<int> upsample_kernel_sizes{16, 16, 4, 4};
    bool f0 = true;
    std::string version = "v2";
    std::string vocoder = "HiFi-GAN";
    std::string embedder = "contentvec";

    int embedding_dim() const { return version == "v1" ? 256 : 768; }
    int hop() const;
    void check() const;
    static VoiceConfig standard(int sample_rate, const std::string & version);
    static VoiceConfig from_gguf(const Gguf & f);
};

}
