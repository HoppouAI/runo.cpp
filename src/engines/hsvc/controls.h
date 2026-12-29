// the 100 Hz curves hsvc sings from: pitch, voicing confidence, loudness and loudness above 3 kHz
#pragma once

#include "dsp.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace hsvc {

struct Controls {
    std::vector<float> f0, conf, energy, hf;
    float              voice_floor = -58.0f;

    int frames() const { return (int) f0.size(); }
};

inline void measure_energy(const std::vector<float> & wav, int frames, std::vector<float> & energy, std::vector<float> & hf) {
    constexpr int hop = 480, win = 960, high = 64;
    energy.resize(frames);
    hf.resize(frames);
    const Stft       stft(1024, hop, win);
    std::vector<Cpx> spec((size_t) stft.frames(wav.size()) * stft.bins());
    stft.forward(wav.data(), nullptr, wav.size(), spec.data(), nullptr);
    for (int f = 0; f < frames; f++) {
        double sum = 0;
        for (int i = 0; i < win; i++) {
            const int64_t at = (int64_t) f * hop - hop / 2 + i;
            if (at >= 0 && at < (int64_t) wav.size()) sum += (double) wav[at] * wav[at];
        }
        energy[f]       = 20.0f * std::log10(std::max(1e-6f, (float) std::sqrt(sum / win + 1e-12)));
        double      top = 0;
        const Cpx * row = spec.data() + (size_t) f * stft.bins();
        for (int k = high; k < stft.bins(); k++) top += ((double) row[k].re * row[k].re + (double) row[k].im * row[k].im) / (512.0 * 512.0);
        hf[f] = 20.0f * std::log10(std::max(1e-6f, (float) std::sqrt(top / 449.0 + 1e-12)));
    }
}

inline float quantile(std::vector<float> v, double q) {
    std::sort(v.begin(), v.end());
    const double at = q * (double) (v.size() - 1);
    const size_t a  = (size_t) at, b = std::min(a + 1, v.size() - 1);
    return (float) (v[a] + (v[b] - v[a]) * (at - (double) a));
}

// levels the recording to what the model was trained on, drops pitch found in room noise and bridges tiny voicing holes
inline void clean_controls(Controls & c) {
    const int T   = c.frames();
    auto      sig = [](float x) { return 1.0f / (1.0f + std::exp(-x)); };
    for (float & v : c.conf) v = std::clamp(v, 0.0f, 1.0f);
    if (T >= 16) {
        const float p98 = quantile(c.energy, 0.98), p10 = quantile(c.energy, 0.10);
        double      power = 0, active = 0, voiced = 0;
        for (int i = 0; i < T; i++) {
            if (c.f0[i] > 1.0f && c.conf[i] >= 0.30f) voiced++;
            if (c.energy[i] < p98 - 22.0f || c.energy[i] <= -68.0f) continue;
            power += std::pow(10.0, c.energy[i] / 10.0);
            active++;
        }
        const bool  dynamic = p98 > -68.0f && p98 - p10 > 12.0f, sustained = p98 > -58.0f && voiced / T > 0.20;
        const float rms  = 10.0f * (float) std::log10(std::max(1e-12, power / std::max(1.0, active)));
        const float gain = dynamic || sustained ? std::min(std::clamp(-17.5f - rms, -10.0f, 42.0f), std::clamp(-10.5f - p98, -10.0f, 42.0f)) : 0.0f;
        const bool  room = dynamic && p10 > -70.0f && gain > 0.0f;
        for (int i = 0; i < T; i++) {
            const float g = room ? gain * sig((c.energy[i] - (p10 + 6.0f)) / 3.5f) : gain;
            c.energy[i]   = std::clamp(c.energy[i] + g, -100.0f, 0.0f);
            c.hf[i]       = std::clamp(c.hf[i] + g, -100.0f, 0.0f);
        }
    }
    const float peak = T >= 8 ? quantile(c.energy, 0.98) : *std::max_element(c.energy.begin(), c.energy.end());
    c.voice_floor    = std::clamp(peak - 34.0f, -58.0f, -42.0f);
    const float       tail = std::max(-58.0f, c.voice_floor - 8.0f);
    std::vector<char> keep(T), maybe(T), step(T, 0);
    for (int i = 0; i < T; i++) {
        const bool voiced = c.f0[i] > 1.0f, low = c.energy[i] < c.voice_floor, weak = c.energy[i] < c.voice_floor + 8.0f && c.conf[i] < 0.20f;
        keep[i]           = voiced && !low && !weak;
        maybe[i]          = voiced && c.energy[i] >= tail && c.conf[i] >= 0.08f;
        if (i) step[i] = std::fabs(std::log2(std::max(1.0f, c.f0[i])) - std::log2(std::max(1.0f, c.f0[i - 1]))) <= 2.5f / 12.0f;
    }
    // fading ends of a note stay voiced for up to 4 frames past the floor
    for (int pass = 0; pass < 4; pass++) {
        const std::vector<char> was = keep;
        for (int i = 0; i < T; i++)
            if (maybe[i] && ((i > 0 && was[i - 1] && step[i]) || (i + 1 < T && was[i + 1] && step[i + 1]))) keep[i] = 1;
    }
    for (int i = 0; i < T;) {
        int j = i;
        while (j < T && keep[j] == keep[i]) j++;
        if (keep[i] && T >= 3 && j - i < 3) std::fill(keep.begin() + i, keep.begin() + j, (char) 0);
        i = j;
    }
    for (int i = 0; i < T; i++)
        if (!keep[i]) c.f0[i] = c.conf[i] = 0.0f;
    if (T < 4) return;
    for (int i = 0; i < T;) {
        if (c.f0[i] > 1.0f) {
            i++;
            continue;
        }
        int j = i;
        while (j < T && c.f0[j] <= 1.0f) j++;
        if (j - i <= 2 && i > 0 && j < T) {
            const double left = c.f0[i - 1], right = c.f0[j], vl = c.conf[i - 1], vr = c.conf[j];
            const float  dip = *std::min_element(c.energy.begin() + i, c.energy.begin() + j), edge = std::min(c.energy[i - 1], c.energy[j]);
            if (std::min(vl, vr) >= 0.20 && std::fabs(12.0 * std::log2(right / left)) <= 3.0 && edge - dip <= 8.0f && dip >= tail) {
                for (int g = i; g < j; g++) {
                    const double a = (g - i + 1.0) / (j - i + 1.0);
                    c.f0[g]        = (float) std::pow(2.0, std::log2(left) * (1.0 - a) + std::log2(right) * a);
                    c.conf[g]      = std::max(c.conf[g], (float) (0.65 * (vl * (1.0 - a) + vr * a)));
                }
            }
        }
        i = j;
    }
}

}  // namespace hsvc
