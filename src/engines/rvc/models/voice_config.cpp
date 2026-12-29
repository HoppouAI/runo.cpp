#include "models/voice_config.h"

#include <stdexcept>

namespace rvc {
namespace {

std::vector<int> ints(const Gguf & f, const char * key, std::vector<int> fallback) { return f.has(key) ? f.ints(key) : fallback; }

}

int VoiceConfig::hop() const {
    int h = 1;
    for (int u : upsample_rates) h *= u;
    return h;
}

void VoiceConfig::check() const {
    const auto within = [](int v, int lo, int hi) { return v >= lo && v <= hi; };
    const auto all = [&](const std::vector<int> & v, size_t most, int lo, int hi) {
        for (int x : v)
            if (!within(x, lo, hi)) return false;
        return !v.empty() && v.size() <= most;
    };
    bool ok = within(sample_rate, 16000, 48000) && within(inter_channels, 2, 1024) && inter_channels % 2 == 0 && within(n_heads, 1, 16) && within(n_layers, 1, 12);
    ok = ok && within(spk_embed_dim, 1, 4096) && all(upsample_rates, 6, 1, 32) && all(upsample_kernel_sizes, 6, 1, 64) && upsample_kernel_sizes.size() == upsample_rates.size();
    ok = ok && all(resblock_kernel_sizes, 4, 1, 31) && resblock_dilations.size() == resblock_kernel_sizes.size();
    for (const auto & d : resblock_dilations) ok = ok && all(d, 4, 1, 32);
    if (!ok || hop() * 100 != sample_rate) throw std::runtime_error("this voice was made with settings that are not supported");
    if (version != "v1" && version != "v2") throw std::runtime_error("unknown rvc version " + version);
}

VoiceConfig VoiceConfig::standard(int sample_rate, const std::string & version) {
    VoiceConfig c;
    c.sample_rate = sample_rate;
    c.version = version;
    bool v2 = version != "v1";
    if (sample_rate == 32000) {
        c.upsample_rates = v2 ? std::vector<int>{10, 8, 2, 2} : std::vector<int>{10, 4, 2, 2, 2};
        c.upsample_kernel_sizes = v2 ? std::vector<int>{20, 16, 4, 4} : std::vector<int>{16, 16, 4, 4, 4};
    } else if (sample_rate == 48000) {
        c.upsample_rates = v2 ? std::vector<int>{12, 10, 2, 2} : std::vector<int>{10, 6, 2, 2, 2};
        c.upsample_kernel_sizes = v2 ? std::vector<int>{24, 20, 4, 4} : std::vector<int>{16, 16, 4, 4, 4};
    } else if (sample_rate != 40000) {
        throw std::runtime_error("no standard config for " + std::to_string(sample_rate) + " Hz");
    }
    return c;
}

VoiceConfig VoiceConfig::from_gguf(const Gguf & f) {
    auto kind = f.str("rvc.kind");
    if (kind != "voice" && kind != "generator") throw std::runtime_error("not a voice model");
    const int rate = static_cast<int>(f.num("rvc.sample_rate", 40000));
    VoiceConfig c = f.has("rvc.upsample_rates") ? VoiceConfig{} : standard(rate, f.str("rvc.version", "v2"));
    c.sample_rate = rate;
    auto geti = [&](const char * k, int fb) { return static_cast<int>(f.num(k, fb)); };
    c.inter_channels = geti("rvc.inter_channels", c.inter_channels);
    c.hidden_channels = geti("rvc.hidden_channels", c.hidden_channels);
    c.filter_channels = geti("rvc.filter_channels", c.filter_channels);
    c.n_heads = geti("rvc.n_heads", c.n_heads);
    c.n_layers = geti("rvc.n_layers", c.n_layers);
    c.kernel_size = geti("rvc.kernel_size", c.kernel_size);
    c.gin_channels = geti("rvc.gin_channels", c.gin_channels);
    c.spk_embed_dim = geti("rvc.spk_embed_dim", c.spk_embed_dim);
    c.upsample_initial_channel = geti("rvc.upsample_initial_channel", c.upsample_initial_channel);
    c.resblock_kernel_sizes = ints(f, "rvc.resblock_kernel_sizes", c.resblock_kernel_sizes);
    c.upsample_rates = ints(f, "rvc.upsample_rates", c.upsample_rates);
    c.upsample_kernel_sizes = ints(f, "rvc.upsample_kernel_sizes", c.upsample_kernel_sizes);
    auto dil = ints(f, "rvc.resblock_dilation_sizes", {});
    if (!dil.empty()) {
        size_t n = c.resblock_kernel_sizes.size();
        if (n == 0 || dil.size() % n) throw std::runtime_error("bad resblock dilation sizes");
        size_t per = dil.size() / n;
        c.resblock_dilations.assign(n, {});
        for (size_t i = 0; i < n; ++i) c.resblock_dilations[i].assign(dil.begin() + i * per, dil.begin() + (i + 1) * per);
    }
    c.f0 = f.num("rvc.f0", 1) != 0;
    c.version = f.str("rvc.version", "v2");
    c.vocoder = f.str("rvc.vocoder", "HiFi-GAN");
    c.embedder = f.str("rvc.embedder", "contentvec");
    c.check();
    return c;
}

}
