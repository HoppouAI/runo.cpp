#include <cmath>

#include "models/synth_graph.h"

namespace rvc::synth {

std::vector<float> sine_source(const std::vector<float> & f0, int sample_rate, int upp, float lin_w, float lin_b, std::mt19937_64 * rng) {
    const size_t frames = f0.size();
    std::vector<float> out(frames * upp);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    const float sr = static_cast<float>(sample_rate);
    const float two_pi = static_cast<float>(2 * hsvc::kPi);
    double cum = 0;
    float offset = 0;
    for (size_t t = 0; t < frames; ++t) {
        float base = f0[t] / sr;
        bool voiced = f0[t] > 0;
        float amp = voiced ? 0.003f : 0.1f / 3;
        for (int u = 0; u < upp; ++u) {
            float phase = base * static_cast<float>(u + 1) + offset;
            float s = voiced ? std::sin(two_pi * phase) * 0.1f : 0.0f;
            if (rng) s += amp * normal(*rng);
            out[t * upp + u] = std::tanh(lin_w * s + lin_b);
        }
        float rem = std::fmod(base * static_cast<float>(upp) + 0.5f, 1.0f) - 0.5f;
        cum += rem;
        offset = std::fmod(static_cast<float>(cum), 1.0f);
    }
    return out;
}

std::vector<float> harmonic_source(const std::vector<float> & f0, int sample_rate, int upp, const std::vector<float> & weights, float bias, bool linear,
                                   std::mt19937_64 * rng) {
    const size_t frames = f0.size(), n = frames * upp, dim = weights.size();
    std::vector<float> out(n);
    std::normal_distribution<double> normal(0.0, 1.0);
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    std::vector<double> phase(dim, 0.0);
    for (size_t h = 1; h < dim && rng; ++h) phase[h] = uniform(*rng);
    const double scale = static_cast<double>(frames) / static_cast<double>(n);
    for (size_t i = 0; i < n; ++i) {
        double f;
        if (linear) {
            double src = std::max(0.0, (static_cast<double>(i) + 0.5) * scale - 0.5);
            size_t i0 = static_cast<size_t>(src), i1 = std::min(i0 + 1, frames - 1);
            double l = src - static_cast<double>(i0);
            f = (1 - l) * f0[i0] + l * f0[i1];
        } else {
            f = f0[i / upp];
        }
        bool voiced = f > 0;
        double amp = voiced ? 0.003 : 0.1 / 3, acc = bias;
        for (size_t h = 0; h < dim; ++h) {
            double rad = std::fmod(f * static_cast<double>(h + 1) / sample_rate, 1.0);
            phase[h] = std::fmod(phase[h] + rad, 1.0);
            double s = voiced ? std::sin(2 * hsvc::kPi * phase[h]) * 0.1 : 0.0;
            if (rng) s += amp * normal(*rng);
            acc += weights[h] * s;
        }
        out[i] = static_cast<float>(std::tanh(acc));
    }
    return out;
}

}
