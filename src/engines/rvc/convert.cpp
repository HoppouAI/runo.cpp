#include "convert.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <optional>

#include "audio/envelope.h"
#include "audio/filters.h"
#include "infer/f0_tools.h"
#include "infer/retrieval.h"
#include "models/synthesizer.h"

namespace rvc {

struct Voice::Parts {
    Synthesizer synth;
    std::optional<VoiceIndex> index;

    Parts(const Gguf & file, hsvc::Device & dev) : synth(file, dev), index(load_index(file, synth.config().embedding_dim(), dev)) {}
};

namespace {

constexpr int kRate = 16000, kHop = 160, kPad = kRate, kQuery = 6 * kRate, kCenter = 38 * kRate, kMost = 41 * kRate;

void limit_peak(std::vector<float> & x, float limit) {
    float peak = 0;
    for (float v : x) peak = std::max(peak, std::abs(v));
    if (peak > limit)
        for (auto & v : x) v *= limit / peak;
}

// long takes are cut where they are quietest, close to every 38 s
std::vector<size_t> split_points(const std::vector<float> & x) {
    std::vector<size_t> out;
    if (x.size() + kHop <= static_cast<size_t>(kMost)) return out;
    const auto pad = pad_reflect(x, kHop / 2, kHop / 2);
    std::vector<double> sum(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        double acc = 0;
        for (int k = 0; k < kHop; ++k) acc += pad[i + k];
        sum[i] = std::abs(acc);
    }
    for (size_t t = kCenter; t < x.size(); t += kCenter) {
        const size_t lo = t - kQuery, hi = std::min(t + kQuery, x.size());
        out.push_back(static_cast<size_t>(std::min_element(sum.begin() + static_cast<int64_t>(lo), sum.begin() + static_cast<int64_t>(hi)) - sum.begin()));
    }
    return out;
}

// rvc breathes noise into silence, so far below the loudest part the recording's own silence wins
void keep_silence(const std::vector<float> & source, std::vector<float> & out) {
    const auto level = rms_frames(source, 400, kHop);
    const float top = level.empty() ? 0.0f : *std::max_element(level.begin(), level.end());
    if (top <= 0) {
        std::fill(out.begin(), out.end(), 0.0f);
        return;
    }
    const int n = static_cast<int>(level.size()), reach = 6;
    std::vector<float> gain(level.size());
    for (int i = 0; i < n; ++i) {
        float near = 0;
        for (int k = std::max(0, i - reach); k <= std::min(n - 1, i + reach); ++k) near = std::max(near, level[k]);
        const float db = 20 * std::log10(std::max(near / top, 1e-9f));
        gain[i] = std::clamp((db + 70) / 15, 0.0f, 1.0f);
    }
    const auto wide = interpolate_linear(gain, out.size());
    for (size_t i = 0; i < out.size(); ++i) out[i] *= wide[i];
}

int whole(const Gguf & f, const char * key, int fallback) { return static_cast<int>(std::clamp<int64_t>(f.num(key, fallback), 0, 1 << 30)); }

}

bool is_voice(const std::string & path) {
    Gguf f(path);
    return f.str("general.architecture") == "rvc" && f.str("rvc.kind") == "voice";
}

Info read_info(const std::string & path) {
    Gguf f(path);
    if (f.str("general.architecture") != "rvc" || f.str("rvc.kind") != "voice") throw std::runtime_error(path + " is not an rvc voice");
    Info i;
    i.name = f.str("rvc.model_name", f.str("general.name"));
    i.version = f.str("rvc.version", "v2");
    i.embedder = f.str("rvc.embedder", "contentvec");
    if (i.embedder.empty() || i.embedder == "None") i.embedder = "contentvec";
    i.rate = whole(f, "rvc.sample_rate", 40000);
    i.speakers = std::max(1, whole(f, "rvc.speakers", 1));
    i.epoch = whole(f, "rvc.epoch", 0);
    i.step = whole(f, "rvc.step", 0);
    i.indexed = f.has("rvc.index.dim");
    return i;
}

Voice::Voice(const std::string & path, hsvc::Device & dev) : parts_(std::make_unique<Parts>(Gguf(path), dev)) {}
Voice::~Voice() = default;
size_t Voice::bytes() const { return parts_->synth.bytes() + (parts_->index && parts_->index->card ? parts_->index->card->bytes() : 0); }

std::vector<float> Voice::convert(hsvc::Device & dev, const Listener & ears, const std::vector<float> & wav, int rate, const Options & opt) {
    using Clock = std::chrono::steady_clock;
    const auto & cfg = parts_->synth.config();
    const bool first = cfg.version == "v1", guarded = cfg.f0 && opt.protect < 0.5f;
    const int dim = cfg.embedding_dim();
    double spent[4] = {};
    auto from = Clock::now();
    const auto clock = [&](int which) {
        const auto now = Clock::now();
        spent[which] += std::chrono::duration<double>(now - from).count();
        from = now;
    };
    const auto tell = [&](const char * stage, double done) {
        if (opt.progress) opt.progress(stage, done);
        if (opt.cancelled && opt.cancelled()) throw Cancelled();
    };

    auto audio = hsvc::resample(wav, rate, kRate);
    if (audio.size() < static_cast<size_t>(kRate) / 10) throw std::runtime_error("the audio is too short");
    limit_peak(audio, 0.95f);
    const auto clean = highpass_48hz(audio, kRate);
    const auto padded = pad_reflect(clean, kPad, kPad);

    std::vector<float> f0;
    std::vector<int32_t> notes;
    if (cfg.f0) {
        std::vector<float> sure;
        ears.pitch.run(dev, padded, static_cast<int>(padded.size() / kHop), f0, sure, [&](double done) { tell("pitch", done); });
        shift_pitch(f0, opt.pitch);
        notes = coarse_pitch(f0);
    }
    clock(0);

    std::vector<size_t> starts{0};
    for (size_t cut : split_points(clean)) starts.push_back(cut / kHop * kHop);
    std::vector<float> out;
    for (size_t part = 0; part < starts.size(); ++part) {
        const size_t begin = starts[part], end = part + 1 < starts.size() ? std::min(starts[part + 1] + 2 * kPad + kHop, padded.size()) : padded.size();
        const size_t heard = (end - begin - 400) / 320 + 1, at = begin / kHop;
        auto feats = ears.content.window(dev, padded.data() + begin, end - begin, static_cast<int>(heard), first ? 9 : 0, first);
        if (feats.size() != heard * dim) throw std::runtime_error("this voice needs a different content model");
        clock(1);
        const auto raw = guarded ? feats : std::vector<float>{};
        if (parts_->index) blend_with_index(dev, *parts_->index, feats, static_cast<int>(heard), opt.index);
        clock(2);
        SynthInput in;
        size_t frames = std::min((end - begin) / kHop, heard * 2);
        if (part + 1 < starts.size()) frames = std::min(frames, (starts[part + 1] + 2 * kPad - begin) / kHop);
        if (cfg.f0) frames = std::min(frames, f0.size() - at);
        in.frames = static_cast<int>(frames);
        in.speaker = opt.speaker;
        in.phone.resize(frames * dim);
        for (size_t t = 0; t < frames; ++t) {
            const float keep = guarded && f0[at + t] <= 0 ? opt.protect : 1.0f;
            const float * a = &feats[t / 2 * dim], * b = guarded ? &raw[t / 2 * dim] : a;
            for (int c = 0; c < dim; ++c) in.phone[t * dim + c] = keep < 1 ? a[c] * keep + b[c] * (1 - keep) : a[c];
        }
        if (cfg.f0) {
            in.pitch.assign(notes.begin() + static_cast<int64_t>(at), notes.begin() + static_cast<int64_t>(at + frames));
            in.pitchf.assign(f0.begin() + static_cast<int64_t>(at), f0.begin() + static_cast<int64_t>(at + frames));
        }
        SynthNoise noise;
        noise.enabled = opt.noise;
        noise.seed = opt.seed + part;
        const auto sung = parts_->synth.infer(in, noise);
        const size_t trim = static_cast<size_t>(cfg.sample_rate) * (kPad / kRate);
        if (sung.size() > 2 * trim) out.insert(out.end(), sung.begin() + static_cast<int64_t>(trim), sung.end() - static_cast<int64_t>(trim));
        clock(3);
        tell("singing", static_cast<double>(part + 1) / static_cast<double>(starts.size()));
    }
    if (out.empty()) throw std::runtime_error("the audio is too short");
    if (opt.loudness > 0) mix_rms(clean, kRate, out, cfg.sample_rate, 1 - std::min(1.0f, opt.loudness));
    limit_peak(out, 0.99f);
    out = hsvc::resample(out, cfg.sample_rate, 48000);
    out.resize(static_cast<size_t>(std::llround(static_cast<double>(wav.size()) * 48000.0 / rate)), 0.0f);
    keep_silence(audio, out);
    std::fprintf(stderr, "[rvc] pitch %.2f s, listening %.2f s, index %.2f s, singing %.2f s\n", spent[0], spent[1], spent[2], spent[3]);
    return out;
}

}
