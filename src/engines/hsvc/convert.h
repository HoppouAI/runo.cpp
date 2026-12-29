// sings one recording again with a trained voice
#pragma once

#include "content.h"
#include "pitch.h"
#include "rmvpe.h"
#include "voice.h"

#include <functional>
#include <memory>
#include <random>

namespace hsvc {

struct Options {
    int                speaker = 0;
    float              pitch   = 0.0f;  // semitones
    float              breath  = 1.0f;  // level of the noise part
    float              index   = 0.0f;  // how far to lean on the training takes, 0 to 1
    uint64_t           seed    = 0;
    std::vector<float> noise;           // fixed noise for tests, empty makes it from the seed
    std::function<void(const char * stage, double done)> progress;
    std::function<bool()>                                cancelled;
};

struct Cancelled : std::runtime_error {
    Cancelled() : std::runtime_error("cancelled") {}
};

struct Shared {
    Weights                  w;
    std::unique_ptr<Weights> wr;
    Content                  content;
    Pitch                    pitch;
    std::unique_ptr<Rmvpe>   rmvpe;

    // without an rmvpe file the smaller hspe model finds the pitch
    Shared(const std::string & path, const std::string & better, Device & dev) : w(path, "hsvc-shared", &dev), content(w), pitch(w) {
        if (better.empty()) return;
        wr    = std::make_unique<Weights>(better, "hsvc-rmvpe", &dev);
        rmvpe = std::make_unique<Rmvpe>(*wr);
    }

    size_t bytes() const { return w.bytes() + (wr ? wr->bytes() : 0); }
};

struct Features {
    std::vector<float> content;  // [frames][768] at 100 Hz
    Controls           controls;
};

inline std::vector<float> stretch_frames(const std::vector<float> & x, int dim, int size) {
    const int          n = (int) (x.size() / dim);
    std::vector<float> out((size_t) size * dim);
    parallel_for(size, [&](int a, int b) {
        for (int i = a; i < b; i++) {
            const double at = std::max(0.0, (i + 0.5) * n / size - 0.5);
            const int    l  = std::min((int) at, n - 1), r = std::min(l + 1, n - 1);
            const float  m  = (float) (at - l);
            for (int k = 0; k < dim; k++) out[(size_t) i * dim + k] = x[(size_t) l * dim + k] * (1.0f - m) + x[(size_t) r * dim + k] * m;
        }
    }, 256);
    return out;
}

// wav is mono 48 kHz cut to whole frames, wav16 the same at 16 kHz
inline Features listen(Device & dev, const Shared & shared, const Voice & voice, const std::vector<float> & wav, const std::vector<float> & wav16, const Options & opt) {
    const int  frames = (int) (wav.size() / Voice::kHop);
    Features   out;
    Controls & c    = out.controls;
    auto       tell = [&](const char * stage) {
        return [&opt, stage](double done) {
            if (opt.progress) opt.progress(stage, done);
            if (opt.cancelled && opt.cancelled()) throw Cancelled();
        };
    };
    if (shared.rmvpe) shared.rmvpe->run(dev, wav16, frames, c.f0, c.conf, tell("pitch"));
    else shared.pitch.run(dev, wav16, frames, c.f0, c.conf, tell("pitch"));
    std::vector<float> heard = shared.content.run(dev, wav16, tell("listening"));
    std::vector<float> leaned;
    if (opt.index > 0 && voice.indexed()) {
        leaned = heard;
        voice.retrieve(dev, leaned, c.f0, std::min(1.0f, opt.index));
    }
    out.content = stretch_frames(heard, Voice::kContent, frames);
    measure_energy(wav, frames, c.energy, c.hf);
    clean_controls(c);
    if (!leaned.empty()) {
        // quiet unvoiced frames keep what was heard, or room noise turns into consonants
        const std::vector<float> wide = stretch_frames(leaned, Voice::kContent, frames);
        for (int t = 0; t < frames; t++) {
            const float keep = c.f0[t] > 1.0f ? 1.0f : 1.0f / (1.0f + std::exp(-(c.energy[t] - (c.voice_floor + 6.0f)) / 3.0f));
            for (int k = 0; k < Voice::kContent; k++) {
                float & v = out.content[(size_t) t * Voice::kContent + k];
                v         = wide[(size_t) t * Voice::kContent + k] * keep + v * (1.0f - keep);
            }
        }
    }
    if (opt.pitch != 0)
        for (float & f : c.f0) f = f > 1.0f ? f * std::pow(2.0f, opt.pitch / 12.0f) : 0.0f;
    return out;
}

// 10 s at a time, the oscillator and the noise run on across the cuts
inline std::vector<float> sing(Device & dev, const Voice & voice, const Features & f, const Options & opt) {
    constexpr int            chunk = 1000, before = 60, after = 3, hop = Voice::kHop, fade = 240;
    const int                T     = f.controls.frames();
    const std::vector<float> clean = source_pitch(f.controls.f0);
    std::vector<float>       noise = opt.noise;
    if (noise.empty()) {
        std::mt19937_64                 rng(opt.seed);
        std::normal_distribution<float> normal;
        noise.resize((size_t) T * hop);
        for (float & v : noise) v = normal(rng);
    }
    if (noise.size() < (size_t) T * hop) throw std::runtime_error("not enough noise");
    const int          size = T <= chunk + 200 ? T : chunk;
    std::vector<float> out, tail;
    double             turns = 0;
    for (int at = 0; at < T; at += size) {
        const int                end = std::min(T, at + size), a = std::max(0, at - before), b = std::min(T, end + after);
        const int                ha = std::max(0, a - 1), hb = std::min(T, b + 1);
        const std::vector<float> wide = stretch(clean.data() + ha, hb - ha, (hb - ha) * hop);
        const std::vector<float> pitch(wide.begin() + (int64_t) (a - ha) * hop, wide.begin() + (int64_t) (b - ha) * hop);
        auto                     cut = [&](const std::vector<float> & v) { return std::vector<float>(v.begin() + a, v.begin() + b); };
        const Controls           c{ cut(f.controls.f0), cut(f.controls.conf), cut(f.controls.energy), cut(f.controls.hf), f.controls.voice_floor };
        const std::vector<float> wav = voice.run(dev, f.content.data() + (size_t) a * Voice::kContent, c, pitch, noise.data() + (size_t) a * hop, turns, opt.speaker, opt.breath);
        const int                next = std::max(0, end - before);
        for (int i = 0; i < (next - a) * hop; i++) turns += (double) pitch[i] / 48000.0;
        turns -= std::floor(turns);
        const size_t seam = out.size();
        out.insert(out.end(), wav.begin() + (int64_t) (at - a) * hop, wav.begin() + (int64_t) (end - a) * hop);
        for (int i = 0; i < (int) tail.size() && seam + i < out.size(); i++) {
            const float in = 0.5f * (1.0f - (float) std::cos(kPi * i / (fade - 1)));
            out[seam + i]  = tail[i] * (1.0f - in) + out[seam + i] * in;
        }
        const size_t left = (size_t) (end - a) * hop;
        tail.assign(wav.begin() + (int64_t) left, wav.begin() + (int64_t) std::min(wav.size(), left + fade));
        if (tail.size() < fade) tail.clear();
        if (opt.progress) opt.progress("singing", (double) end / T);
        if (opt.cancelled && opt.cancelled()) throw Cancelled();
    }
    for (float & v : out) v = std::clamp(v, -1.0f, 1.0f);
    return out;
}

inline std::vector<float> convert(Device & dev, const Shared & shared, const Voice & voice, std::vector<float> wav, int rate, const Options & opt) {
    const size_t length = (size_t) std::llround((double) wav.size() * 48000.0 / rate);
    wav                 = resample(wav, rate, 48000);
    const size_t frames = wav.size() / Voice::kHop;
    if (frames < 10) throw std::runtime_error("the audio is too short");
    wav.resize(frames * Voice::kHop);
    std::vector<float> out = sing(dev, voice, listen(dev, shared, voice, wav, resample(wav, 48000, 16000), opt), opt);
    // the frame that was cut off comes back as silence so the take keeps its length
    out.resize(length, 0.0f);
    return out;
}

}  // namespace hsvc
