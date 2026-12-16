#include "yue2/slider.h"

#include "common/backend.h"
#include "common/gguf_file.h"
#include "common/log.h"

namespace yue2 {

bool Slider::load_group(const GgufFile & file, const std::string & prefix, int branches, SliderGroup & g, std::string * err) {
    g.branches = branches;
    g.down     = store_->add(file, prefix + "down", GGML_TYPE_F32);
    g.up       = store_->add(file, prefix + "up", GGML_TYPE_F32);
    bool ok    = g.down && g.up;
    if (particles) {
        for (int i = 0; i < 4; i++) {
            const std::string n = std::to_string(i);
            g.router_w[i]       = store_->add(file, prefix + "router." + n + ".weight", GGML_TYPE_F32);
            g.router_b[i]       = store_->add(file, prefix + "router." + n + ".bias", GGML_TYPE_F32);
            g.net_w[i]          = store_->add(file, prefix + "net." + n + ".weight", GGML_TYPE_F32);
            g.net_b[i]          = store_->add(file, prefix + "net." + n + ".bias", GGML_TYPE_F32);
            ok                  = ok && g.router_w[i] && g.router_b[i] && g.net_w[i] && g.net_b[i];
        }
    }
    if (!ok && err) *err = store_->last_error();
    return ok;
}

bool Slider::load(const std::string & path, std::string * err) {
    GgufFile file;
    if (!file.open(path, err)) {
        return false;
    }
    if (file.arch() != "yue2slider") {
        if (err) *err = path + " is not a yue2 slider (arch " + file.arch() + ")";
        return false;
    }
    const int  n_layer  = (int) file.get_int("yue2slider.block_count", 28);
    const bool particle = file.get_string("yue2slider.kind", "lora") == "particle";
    label_              = file.get_string("yue2slider.label", "");
    scale_              = (float) file.get_float("yue2slider.scale", 1.0);
    store_              = std::make_unique<WeightStore>((size_t) n_layer * 36 + 8);
    if (particle) {
        particles   = store_->add(file, "particles", GGML_TYPE_F32);
        particles_t = store_->add(file, "particles_t", GGML_TYPE_F32);
        if (!particles || !particles_t) {
            if (err) *err = store_->last_error();
            return false;
        }
    }
    layers_.assign((size_t) n_layer, SliderLayer{});
    for (int l = 0; l < n_layer; l++) {
        const std::string p = "blk." + std::to_string(l) + ".";
        if (!load_group(file, p + "qkv.", 3, layers_[(size_t) l].qkv, err) || !load_group(file, p + "o.", 1, layers_[(size_t) l].o, err)) {
            return false;
        }
    }
    if (!store_->alloc(backend().main(), err)) {
        return false;
    }
    LOG_INFO("slider: %s (%s, %d layers, %.1f MiB)", label_.c_str(), particle ? "particle" : "lora", n_layer, (double) store_->bytes() / (1 << 20));
    return true;
}

}  // namespace yue2
