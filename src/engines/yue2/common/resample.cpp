#include "common/audio.h"

#include <cmath>
#include <vector>

namespace yue2 {

namespace {

constexpr int    kHalfTaps  = 32;
constexpr int    kPhases    = 1024;
constexpr double kPi        = 3.14159265358979323846;

double bessel_i0(double x) {
    double sum = 1.0, term = 1.0, half = x / 2.0;
    for (int k = 1; k < 64; k++) {
        term *= (half / k) * (half / k);
        sum += term;
        if (term < 1e-12 * sum) {
            break;
        }
    }
    return sum;
}

// Kaiser windowed sinc, oversampled by kPhases with one extra guard sample.
std::vector<float> build_kernel(double cutoff) {
    const double       beta  = 9.0;
    const int          n     = kHalfTaps * kPhases + 1;
    std::vector<float> table((size_t) n + 1);
    for (int i = 0; i <= n; i++) {
        double x   = (double) i / kPhases;
        double s   = x == 0.0 ? 1.0 : sin(kPi * cutoff * x) / (kPi * cutoff * x);
        double w   = x >= kHalfTaps ? 0.0 : bessel_i0(beta * sqrt(1.0 - (x / kHalfTaps) * (x / kHalfTaps))) / bessel_i0(beta);
        table[(size_t) i] = (float) (cutoff * s * w);
    }
    return table;
}

}  // namespace

Audio audio_resample(const Audio & audio, int target_rate) {
    if (audio.sample_rate == target_rate || audio.samples.empty()) {
        Audio out       = audio;
        out.sample_rate = target_rate;
        return out;
    }
    const double ratio   = (double) audio.sample_rate / target_rate;
    const double cutoff  = ratio > 1.0 ? 0.94 / ratio : 0.94;
    const int    span    = ratio > 1.0 ? (int) ceil(kHalfTaps * ratio) : kHalfTaps;
    const double scale   = ratio > 1.0 ? 1.0 / ratio : 1.0;
    std::vector<float> kernel = build_kernel(cutoff * (ratio > 1.0 ? ratio : 1.0));

    const int64_t in_frames  = audio.frames();
    const int64_t out_frames = (int64_t) llround((double) in_frames / ratio);
    const int     ch         = audio.channels;
    Audio         out;
    out.sample_rate = target_rate;
    out.channels    = ch;
    out.samples.assign((size_t) out_frames * ch, 0.0f);

    for (int64_t j = 0; j < out_frames; j++) {
        double  center = j * ratio;
        int64_t first  = (int64_t) floor(center) - span + 1;
        int64_t last   = (int64_t) floor(center) + span;
        for (int c = 0; c < ch; c++) {
            double acc = 0.0;
            for (int64_t i = first; i <= last; i++) {
                if (i < 0 || i >= in_frames) {
                    continue;
                }
                double dist  = fabs((double) i - center) * scale;
                double pos   = dist * kPhases;
                int    index = (int) pos;
                if (index >= kHalfTaps * kPhases) {
                    continue;
                }
                float frac = (float) (pos - index);
                float w    = kernel[(size_t) index] + (kernel[(size_t) index + 1] - kernel[(size_t) index]) * frac;
                acc += audio.samples[(size_t) (i * ch + c)] * w;
            }
            out.samples[(size_t) (j * ch + c)] = (float) (acc * scale);
        }
    }
    return out;
}

}  // namespace yue2
