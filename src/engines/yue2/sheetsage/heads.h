#pragma once

#include "common/gguf_file.h"
#include "ggml.h"

#include <array>
#include <functional>
#include <map>
#include <string>
#include <vector>

namespace yue2::sheetsage {

constexpr int FRAME_RATE   = 25;
constexpr int BAR_FEATURES = 16 + 16 + 8 + 3;

// weights are kept transposed, one row per input, so every product is a plain row update
struct GruWeights {
    int                in = 0, hidden = 0;
    std::vector<float> w_ih, w_hh, b_ih, b_hh;
};

struct HeadOutput {
    int                size = 0;
    std::vector<float> w, b;
};

// a refined frame head: layer mix, norm and input projection run on the encoder graph, the rest here on the cpu
struct FrameHead {
    std::string          name;
    int                  hidden = 0, mixes = 1;
    struct ggml_tensor * mix    = nullptr;
    struct ggml_tensor * norm_w = nullptr, *norm_b = nullptr;
    struct ggml_tensor * inp_w = nullptr, *inp_b = nullptr;
    std::vector<float>   conv_w[2], conv_b[2];
    std::vector<std::array<GruWeights, 2>> rnn;
    std::map<std::string, HeadOutput>      out;

    void               load(const GgufFile & file, const std::string & head, int layers);
    bool               has(const std::string & output) const { return out.count(output) != 0; }
    // features [frames][hidden] from the graph become the recurrent states, in place
    void               states(std::vector<float> & x, int frames, bool chunked) const;
    std::vector<float> logits(const std::string & output, const std::vector<float> & x, int frames) const;
};

struct RescoreTerm {
    std::string      term;
    float            weight = 0.0f;
    std::vector<int> heads;
};

void softmax_rows(std::vector<float> & values, int size);
void sigmoid_all(std::vector<float> & values);
void parallel_for(int count, const std::function<void(int)> & job);

}  // namespace yue2::sheetsage
