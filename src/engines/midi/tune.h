// how far a recording sits from a 440, the models were made for music that is in tune
#pragma once

#include "../hsvc/dsp.h"

namespace runo::midi {

struct Tuning {
    double cents = 0, sure = 0;
};

inline Tuning find_tuning(const std::vector<float> & x, int rate) {
    const int    n = 8192, hop = 1024, harmonics = 6;
    const double low = 1200 * std::log2(65.0 / 440), step = 5.0;
    if ((int) x.size() < n) return {};
    const int           frames = 1 + (int) ((x.size() - n) / hop), count = (int) std::ceil((1200 * std::log2(1000.0 / 440) - low) / step);
    const hsvc::PowerFft fft(n);
    std::vector<float>  window(n);
    for (int i = 0; i < n; i++) window[i] = (float) (0.5 - 0.5 * std::cos(2 * hsvc::kPi * i / (n - 1)));
    struct Sum {
        double re = 0, im = 0, all = 0;
    };
    std::vector<Sum> sums(frames);
    hsvc::parallel_for(frames, [&](int f0, int f1) {
        std::vector<float> in(n), work, power(n / 2 + 1), s(count);
        for (int f = f0; f < f1; f++) {
            for (int i = 0; i < n; i++) in[i] = x[(size_t) f * hop + i] * window[i];
            fft.run(in.data(), work, power.data());
            for (float & p : power) p = std::sqrt(std::sqrt(p));
            std::fill(s.begin(), s.end(), 0.0f);
            for (int h = 1; h <= harmonics; h++) {
                const float by = (float) std::pow(0.85, h - 1);
                for (int c = 0; c < count; c++) {
                    const double bin = h * 440 * std::exp2((low + c * step) / 1200) * n / rate;
                    if (bin >= n / 2 - 1) break;
                    const int   at   = (int) bin;
                    const float rest = (float) (bin - at);
                    s[c] += by * ((1 - rest) * power[at] + rest * power[at + 1]);
                }
            }
            const float top = *std::max_element(s.begin(), s.end());
            for (int c = 1; c + 1 < count && top > 0; c++) {
                const double a = s[c - 1], b = s[c], d = s[c + 1];
                if (!(b > a && b >= d && b > 0.5 * top)) continue;
                const double at = low + c * step + std::clamp(0.5 * (a - d) / (a - 2 * b + d - 1e-12), -1.0, 1.0) * step, turn = 2 * hsvc::kPi * at / 100;
                sums[f].re += b * std::cos(turn);
                sums[f].im += b * std::sin(turn);
                sums[f].all += b;
            }
        }
    }, 16);
    Sum all;
    for (const Sum & s : sums) {
        all.re += s.re;
        all.im += s.im;
        all.all += s.all;
    }
    if (all.all <= 0) return {};
    return { std::atan2(all.im, all.re) * 100 / (2 * hsvc::kPi), std::hypot(all.re, all.im) / all.all };
}

}  // namespace runo::midi
