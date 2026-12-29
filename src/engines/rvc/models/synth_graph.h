#pragma once

#include <cstdint>
#include <random>
#include <string>
#include <vector>

#include "../../hsvc/dsp.h"
#include "ggml.h"
#include "models/voice_config.h"
#include "nn/graph.h"
#include "nn/text.h"
#include "nn/weights.h"

namespace rvc::synth {

struct EncoderOut {
    ggml_tensor * m;
    ggml_tensor * logs;
};

// phone is channel-fast [dim, T], pitch is i32 [T] or null, outputs are channel-fast [inter, T]
EncoderOut text_encoder(ggml_context * ctx, const WeightStore & w, const VoiceConfig & c, ggml_tensor * phone, ggml_tensor * pitch);

// z and the result are time-fast [T, inter], g is [gin, 1], flip is i32 reversed channel indices
ggml_tensor * flow_reverse(ggml_context * ctx, const WeightStore & w, const VoiceConfig & c, ggml_tensor * z, ggml_tensor * g, ggml_tensor * flip);

// conv names are format strings taking the dilation index, an empty conv2 means a single conv per dilation
ggml_tensor * resblock(ggml_context * ctx, const WeightStore & w, ggml_tensor * x, const std::vector<int> & dilations, const std::string & conv1,
                       const std::string & conv2, float slope);

// covers nsf and mrf hifigan, har is the time-fast [T * hop, 1] harmonic source, result is [T * hop, 1]
ggml_tensor * nsf_decoder(ggml_context * ctx, const WeightStore & w, const VoiceConfig & c, ggml_tensor * z, ggml_tensor * har, ggml_tensor * g);

// noise_seed < 0 turns the adain noise off
ggml_tensor * refinegan_decoder(GraphRun & run, const WeightStore & w, const VoiceConfig & c, ggml_tensor * z, ggml_tensor * har, ggml_tensor * g, float noise_seed);

std::vector<float> sine_source(const std::vector<float> & f0, int sample_rate, int upp, float lin_w, float lin_b, std::mt19937_64 * rng);
std::vector<float> harmonic_source(const std::vector<float> & f0, int sample_rate, int upp, const std::vector<float> & weights, float bias, bool linear,
                                   std::mt19937_64 * rng);

}
