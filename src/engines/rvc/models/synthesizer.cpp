#include "models/synthesizer.h"

#include <algorithm>
#include <stdexcept>

#include "models/synth_graph.h"
#include "nn/ops.h"

namespace rvc {

namespace {

// long inputs decode this many frames at a time so conv scratch stays small on small gpus
constexpr int kWindow = 1000;

}

Synthesizer::Synthesizer(const Gguf & file, Device & dev) : cfg_(VoiceConfig::from_gguf(file)), dev_(dev), weights_(file, dev) {
    if (cfg_.vocoder == "MRF HiFi-GAN") vocoder_ = Vocoder::mrf;
    else if (cfg_.vocoder == "RefineGAN") vocoder_ = Vocoder::refinegan;
    else if (cfg_.vocoder != "HiFi-GAN") throw std::runtime_error("unknown vocoder " + cfg_.vocoder);
    if (vocoder_ != Vocoder::hifigan && !cfg_.f0) throw std::runtime_error(cfg_.vocoder + " needs a pitch guided model");
    if (vocoder_ == Vocoder::refinegan) {
        har_w_ = weights_.host("dec.m_source.merge.0.weight");
    } else if (cfg_.f0) {
        har_w_ = weights_.host("dec.m_source.l_linear.weight");
        har_b_ = weights_.host("dec.m_source.l_linear.bias").at(0);
    }
    nn::need(weights_.get("emb_g.weight")->ne[1] >= cfg_.spk_embed_dim, "speakers");
    if (auto pitch = weights_.find("enc_p.emb_pitch.weight")) nn::need(pitch->ne[1] >= 256, "pitch");
    else nn::need(!cfg_.f0, "pitch");
}

void Synthesizer::check(const SynthInput & in) const {
    if (in.frames <= 0) throw std::runtime_error("nothing to synthesize");
    if (in.phone.size() != static_cast<size_t>(in.frames) * cfg_.embedding_dim()) throw std::runtime_error("phone features do not match the voice embedding size");
    if (cfg_.f0 && (in.pitch.size() != static_cast<size_t>(in.frames) || in.pitchf.size() != static_cast<size_t>(in.frames)))
        throw std::runtime_error("pitch length does not match the features");
    if (in.speaker < 0 || in.speaker >= cfg_.spk_embed_dim) throw std::runtime_error("speaker id out of range");
}

Synthesizer::Shared Synthesizer::shared(GraphRun & run, int speaker) {
    std::vector<int32_t> flip(cfg_.inter_channels);
    for (int i = 0; i < cfg_.inter_channels; ++i) flip[i] = cfg_.inter_channels - 1 - i;
    auto sid = run.input_i32({speaker}, {1, 1, 1, 1});
    return {nn::rows(run.ctx(), weights_.get("emb_g.weight"), sid), run.input_i32(flip, {cfg_.inter_channels, 1, 1, 1})};
}

std::vector<float> Synthesizer::harmonic(const std::vector<float> & pitchf, std::mt19937_64 * rng) const {
    if (!cfg_.f0) return {};
    return vocoder_ == Vocoder::hifigan ? synth::sine_source(pitchf, cfg_.sample_rate, cfg_.hop(), har_w_.at(0), har_b_, rng)
                                        : synth::harmonic_source(pitchf, cfg_.sample_rate, cfg_.hop(), har_w_, har_b_, vocoder_ == Vocoder::refinegan, rng);
}

std::vector<float> Synthesizer::decode_windows(const std::vector<float> & z, int frames, const std::vector<float> & har, int speaker, std::mt19937_64 * rng) {
    const int hop = cfg_.hop(), ctx_frames = vocoder_ == Vocoder::refinegan ? 80 : 24;
    const int window = kWindow;
    std::vector<float> out(static_cast<size_t>(frames) * hop);
    for (int begin = 0; begin < frames; begin += window) {
        const int end = std::min(frames, begin + window), lo = std::max(0, begin - ctx_frames), hi = std::min(frames, end + ctx_frames), n = hi - lo;
        GraphRun run(dev_);
        auto s = shared(run, speaker);
        std::vector<float> zw(static_cast<size_t>(n) * cfg_.inter_channels);
        for (int c = 0; c < cfg_.inter_channels; ++c)
            std::copy_n(&z[static_cast<size_t>(c) * frames + lo], n, &zw[static_cast<size_t>(c) * n]);
        auto x = run.input(zw, {n, cfg_.inter_channels, 1, 1});
        ggml_tensor * h = nullptr;
        if (!har.empty()) h = run.input(std::vector<float>(har.begin() + static_cast<int64_t>(lo) * hop, har.begin() + static_cast<int64_t>(hi) * hop), {static_cast<int64_t>(n) * hop, 1, 1, 1});
        auto wav = vocoder(run, x, h, s.g, rng);
        nn::need(ggml_nelements(wav) == static_cast<int64_t>(n) * hop, "output");
        const auto part = run.compute(wav);
        std::copy_n(&part[static_cast<size_t>(begin - lo) * hop], static_cast<size_t>(end - begin) * hop, &out[static_cast<size_t>(begin) * hop]);
    }
    return out;
}

ggml_tensor * Synthesizer::vocoder(GraphRun & run, ggml_tensor * z, ggml_tensor * har, ggml_tensor * g, std::mt19937_64 * rng) {
    if (vocoder_ != Vocoder::refinegan) return synth::nsf_decoder(run.ctx(), weights_, cfg_, z, har, g);
    float seed = rng ? static_cast<float>((*rng)() % 4096) : -1.0f;
    return synth::refinegan_decoder(run, weights_, cfg_, z, har, g, seed);
}

std::vector<float> Synthesizer::infer(const SynthInput & in, const SynthNoise & noise) {
    check(in);
    std::mt19937_64 rng(noise.seed);
    std::vector<float> z;
    {
        GraphRun run(dev_);
        auto ctx = run.ctx();
        auto s = shared(run, in.speaker);
        auto phone = run.input(in.phone, {cfg_.embedding_dim(), in.frames, 1, 1});
        auto pitch = cfg_.f0 ? run.input_i32(in.pitch, {in.frames, 1, 1, 1}) : nullptr;
        auto enc = synth::text_encoder(ctx, weights_, cfg_, phone, pitch);
        auto m = enc.m;
        if (noise.enabled && noise.scale > 0) {
            std::normal_distribution<float> normal(0.0f, 1.0f);
            std::vector<float> eps(static_cast<size_t>(in.frames) * cfg_.inter_channels);
            for (auto & e : eps) e = normal(rng) * noise.scale;
            auto n = run.input(eps, {cfg_.inter_channels, in.frames, 1, 1});
            m = nn::add(ctx, m, nn::mul(ctx, ggml_exp(ctx, enc.logs), n));
        }
        auto y = synth::flow_reverse(ctx, weights_, cfg_, nn::transpose(ctx, m), s.g, s.flip);
        nn::need(ggml_nelements(y) == static_cast<int64_t>(in.frames) * cfg_.inter_channels, "flow");
        z = run.compute(y);
    }
    auto har = harmonic(in.pitchf, noise.enabled ? &rng : nullptr);
    return decode_windows(z, in.frames, har, in.speaker, noise.enabled ? &rng : nullptr);
}

}
