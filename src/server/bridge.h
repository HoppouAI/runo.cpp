// lets one engine hand work to another inside runo-server, only std types cross it
#pragma once

#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <vector>

namespace runo {

struct CodecRender {
    std::string tags, lyrics, abc, model, vae, solver;
    uint64_t    seed  = 0;
    int         steps = 0;
    std::vector<int>   ref_tokens;   // a real clip the renderer hears in front of every piece
    std::vector<float> ref_latents;  // its yue2 vae latents, [ref_tokens * 64]
    std::function<bool(std::vector<int> & more)>          pull;  // blocks for new codes, false once the song has no more
    std::function<void(const float * stereo, size_t frames)> audio;  // 48 kHz interleaved stereo, in order
    std::function<bool()>                                  cancelled;
};

using CodecRenderer = std::function<bool(const CodecRender & job, std::string * err)>;

struct Bridge {
    std::mutex    mu;
    CodecRenderer yue2;
};

inline Bridge & bridge() {
    static Bridge b;
    return b;
}

inline void set_yue2_renderer(CodecRenderer fn) {
    std::lock_guard<std::mutex> lock(bridge().mu);
    bridge().yue2 = std::move(fn);
}

inline CodecRenderer yue2_renderer() {
    std::lock_guard<std::mutex> lock(bridge().mu);
    return bridge().yue2;
}

}  // namespace runo
