#pragma once

#include "yue2/request.h"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace yue2 {

struct RunOutput {
    Request              request;  // enriched with abc, abc_ids and semantic_tokens
    PlanResult           plan;
    SemanticResult       semantic;
    std::vector<float>   latents;
    Audio                audio;
    std::vector<uint8_t> encoded;
    std::string          mime;
    std::string          extension;
    double               nar_seconds   = 0.0;
    double               vae_seconds   = 0.0;
    double               total_seconds = 0.0;

    nlohmann::json summary() const;
};

// Runs the stages selected by request.stage, honouring passthrough tokens.
bool run_request(Pipeline & pipeline, const Request & request, const Callbacks & cb, RunOutput & out, std::string * err);
// plan and semantic stages of every song in one batched pass, then each song renders in turn, no streaming
using ClipDoneFn = std::function<void(size_t index, const RunOutput & out)>;

bool run_request_batch(Pipeline & pipeline, const std::vector<Request> & requests, const std::vector<Callbacks> & cbs, std::vector<RunOutput> & outs,
                       std::string * err, const ClipDoneFn & on_done = {});

std::vector<uint8_t> encode_audio(const Audio & audio, const std::string & format, int mp3_bitrate, std::string & mime, std::string & extension);

}  // namespace yue2
