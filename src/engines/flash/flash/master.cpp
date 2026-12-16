#include "flash/master.h"

#include <algorithm>
#include <cmath>
#include <thread>

namespace flash {

namespace {

constexpr int    RATE        = 48000;
constexpr int    HOP         = RATE / 10;
constexpr double TARGET_LUFS = -16.0;
constexpr int    HALF        = 135;
constexpr int    TAPS        = 2 * HALF + 1;

// bs.1770 k weighting at 48 kHz, two biquads (b0 b1 b2 a0 a1 a2)
const double K_WEIGHT[2][6] = {
    { 1.53512485958697, -2.69169618940638, 1.19839281085285, 1, -1.69065929318241, 0.73248077421585 },
    { 1, -2, 1, 1, -1.99004745483398, 0.99007225036621 },
};

std::vector<float> make_fir() {
    std::vector<float> fir(TAPS);
    const double       pi = std::acos(-1.0);
    for (int i = 0; i < TAPS; i++) {
        const double phase = (i - HALF) * (0.95 / 4);
        const double sinc  = phase == 0 ? 1.0 : std::sin(pi * phase) / (pi * phase);
        const double c     = std::cos(std::clamp(phase, -32.0, 32.0) * pi / 64);
        fir[i]             = (float) (sinc * c * c * (0.95 / 4));
    }
    return fir;
}

// one channel through resample_poly(up 4) with the shared fir, then the knee, then back down
void process_channel(const float * in, size_t frames, size_t stride, float gain, float * out) {
    static const std::vector<float> fir = make_fir();
    const float threshold = (float) std::pow(10.0, -0.01 / 20);
    const float knee      = (float) std::pow(10.0, -2.0 / 20);
    const float room      = threshold - knee;
    const size_t n_up     = frames * 4;
    std::vector<float> up(n_up);
    for (size_t m = 0; m < n_up; m++) {
        // y[m] = sum_k 4 h[k] u[m - k + HALF], u is zero except at multiples of 4
        double acc = 0;
        const long long base = (long long) m + HALF;
        long long       k0   = base % 4;
        for (long long k = k0; k < TAPS; k += 4) {
            const long long src = (base - k) / 4;
            if (src < 0 || src >= (long long) frames) continue;
            acc += 4.0 * fir[k] * in[src * stride] * gain;
        }
        float v   = (float) acc;
        float mag = std::fabs(v);
        if (mag > knee) v = std::copysign(threshold - room * std::exp(-(mag - knee) / room), v);
        up[m] = v;
    }
    for (size_t n = 0; n < frames; n++) {
        double          acc  = 0;
        const long long base = (long long) n * 4 + HALF;
        for (int k = 0; k < TAPS; k++) {
            const long long src = base - k;
            if (src < 0 || src >= (long long) n_up) continue;
            acc += fir[k] * up[src];
        }
        out[n * stride] = std::clamp((float) acc, -1.0f, 1.0f);
    }
}

}  // namespace

double track_gain(const std::vector<float> & pcm) {
    const size_t frames = pcm.size() / 2;
    if (!frames) return 1.0;
    double state[2][2][2] = {};
    std::vector<double> power(frames);
    for (size_t i = 0; i < frames; i++) {
        double sum = 0;
        for (int c = 0; c < 2; c++) {
            double x = pcm[i * 2 + c];
            for (int s = 0; s < 2; s++) {
                const double * k = K_WEIGHT[s];
                // direct form ii transposed, like scipy sosfilt
                double y       = k[0] * x + state[s][c][0];
                state[s][c][0] = k[1] * x - k[4] * y + state[s][c][1];
                state[s][c][1] = k[2] * x - k[5] * y;
                x              = y;
            }
            sum += x * x;
        }
        power[i] = sum;
    }
    if (frames < 4 * HOP) power.resize(4 * HOP, 0.0);
    std::vector<double> energies;
    // python pads per 4 s block, blocks are whole hops except the last one of the song
    const size_t block = (size_t) RATE * 4;
    for (size_t start = 0; start < power.size(); start += block) {
        const size_t end  = std::min(power.size(), start + block);
        const size_t hops = (end - start) / HOP;
        for (size_t h = 0; h < hops; h++) {
            double s = 0;
            for (size_t i = 0; i < (size_t) HOP; i++) s += power[start + h * HOP + i];
            energies.push_back(s / HOP);
        }
    }
    if (energies.size() < 4) return 1.0;
    std::vector<double> audible;
    const double        floor = std::pow(10.0, (-70 + 0.691) / 10);
    for (size_t i = 0; i + 3 < energies.size(); i++) {
        const double b = (energies[i] + energies[i + 1] + energies[i + 2] + energies[i + 3]) * 0.25;
        if (b > floor) audible.push_back(b);
    }
    if (audible.empty()) return 1.0;
    double mean = 0;
    for (double b : audible) mean += b;
    mean /= audible.size();
    double gated = 0;
    size_t count = 0;
    for (double b : audible) {
        if (b >= mean * 0.1) gated += b, count++;
    }
    const double loudness = -0.691 + 10 * std::log10(gated / count);
    return std::pow(10.0, (TARGET_LUFS - loudness) / 20);
}

void soft_clip(std::vector<float> & pcm, float gain) {
    const size_t frames = pcm.size() / 2;
    if (!frames) return;
    std::vector<float> out(pcm.size());
    std::thread left([&] { process_channel(pcm.data(), frames, 2, gain, out.data()); });
    process_channel(pcm.data() + 1, frames, 2, gain, out.data() + 1);
    left.join();
    pcm.swap(out);
}

}  // namespace flash
