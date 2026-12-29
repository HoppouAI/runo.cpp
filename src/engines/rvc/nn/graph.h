// one graph on the device hsvc opened, so both kinds of voice share the same scratch memory
#pragma once

#include <array>
#include <cstdint>
#include <deque>
#include <vector>

#include "../../hsvc/net.h"
#include "nn/ops.h"

namespace rvc {

using hsvc::Device;

class GraphRun {
public:
    explicit GraphRun(Device & dev) : graph_(dev), prev_(nn::conv_impl()) {
        // cuda's direct conv kernel is naive, cublas on im2col columns is much faster there
        const std::string name = ggml_backend_name(dev.gpu);
        nn::set_conv_impl(name.rfind("CUDA", 0) == 0 ? nn::ConvImpl::im2col : nn::ConvImpl::direct);
    }
    ~GraphRun() { nn::set_conv_impl(prev_); }

    ggml_context * ctx() const { return graph_.ctx; }
    ggml_tensor * input(std::vector<float> data, std::array<int64_t, 4> ne) {
        nn::need(static_cast<int64_t>(data.size()) == ne[0] * ne[1] * ne[2] * ne[3], "input size");
        const auto & kept = floats_.emplace_back(std::move(data));
        return graph_.input(kept.data(), GGML_TYPE_F32, ne[0], ne[1], ne[2], ne[3]);
    }
    ggml_tensor * input_i32(std::vector<int32_t> data, std::array<int64_t, 4> ne) {
        nn::need(static_cast<int64_t>(data.size()) == ne[0] * ne[1] * ne[2] * ne[3], "input size");
        const auto & kept = ints_.emplace_back(std::move(data));
        return graph_.input(kept.data(), GGML_TYPE_I32, ne[0], ne[1], ne[2], ne[3]);
    }
    std::vector<float> compute(ggml_tensor * out) {
        graph_.run({out});
        return hsvc::Graph::read(out);
    }

private:
    hsvc::Graph graph_;
    nn::ConvImpl prev_;
    std::deque<std::vector<float>> floats_;
    std::deque<std::vector<int32_t>> ints_;
};

}
