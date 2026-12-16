#pragma once

#include "common/weights.h"

#include <memory>
#include <string>
#include <vector>

namespace yue2 {

// q, k and v share one fused group (block diagonal), o has its own
struct SliderGroup {
    struct ggml_tensor * down = nullptr;
    struct ggml_tensor * up   = nullptr;
    struct ggml_tensor * router_w[4]{};
    struct ggml_tensor * router_b[4]{};
    struct ggml_tensor * net_w[4]{};
    struct ggml_tensor * net_b[4]{};
    int                  branches = 1;
};

struct SliderLayer {
    SliderGroup qkv;
    SliderGroup o;
};

// A composing stage adapter on the AR attention projections, either a routed particle slider or its plain LoRA distill.
class Slider {
  public:
    bool load(const std::string & path, std::string * err);

    bool                             particle() const { return particles != nullptr; }
    float                            scale() const { return scale_; }
    const std::string &              label() const { return label_; }
    const std::vector<SliderLayer> & layers() const { return layers_; }
    size_t                           bytes() const { return store_ ? store_->bytes() : 0; }

    struct ggml_tensor * particles   = nullptr;  // [zdim, n_particles]
    struct ggml_tensor * particles_t = nullptr;  // [n_particles, zdim]

  private:
    bool load_group(const GgufFile & file, const std::string & prefix, int branches, SliderGroup & g, std::string * err);

    std::unique_ptr<WeightStore> store_;
    std::vector<SliderLayer>     layers_;
    std::string                  label_;
    float                        scale_ = 1.0f;
};

struct ActiveSlider {
    const Slider * slider   = nullptr;
    float          strength = 0.0f;
};

}  // namespace yue2
