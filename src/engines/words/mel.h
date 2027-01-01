// log mel spectrogram the way whisper's feature extractor makes it, 128 bins at 16 kHz
#pragma once

#include <algorithm>
#include <cmath>
#include <complex>
#include <thread>
#include <vector>

namespace runo::words {

constexpr int kRate = 16000, kHop = 160, kFft = 400, kBins = 201, kMels = 128;

struct Mel {
    std::vector<float> data;  // [frames, kMels], frame major
    int                frames = 0;
};

class MelMaker {
  public:
    MelMaker() : window(kFft), turn(kFft), first(kMels), rows(kMels) {
        const double pi = 3.14159265358979323846;
        for (int i = 0; i < kFft; i++) {
            window[i] = (float) (0.5 - 0.5 * std::cos(2 * pi * i / kFft));
            turn[i]   = std::polar(1.0f, (float) (-2 * pi * i / kFft));
        }
        const double top = to_mel(kRate / 2.0);
        std::vector<double> edge(kMels + 2);
        for (int i = 0; i < kMels + 2; i++) edge[i] = to_hz(top * i / (kMels + 1));
        for (int b = 0; b < kMels; b++) {
            const double lo = edge[b], mid = edge[b + 1], hi = edge[b + 2];
            first[b] = -1;
            for (int k = 0; k < kBins; k++) {
                const double hz = (double) k * kRate / kFft;
                const double w  = std::min((hz - lo) / (mid - lo), (hi - hz) / (hi - mid));
                if (w <= 0) {
                    if (first[b] >= 0) break;
                    continue;
                }
                if (first[b] < 0) first[b] = k;
                rows[b].push_back((float) (w * 2.0 / (hi - lo)));
            }
            first[b] = std::max(first[b], 0);
        }
    }

    Mel make(const float * pcm, size_t n) const {
        Mel out;
        out.frames = (int) std::max<size_t>(1, n / kHop);
        out.data.resize((size_t) out.frames * kMels);
        const int workers = std::clamp((int) std::thread::hardware_concurrency() / 2, 1, 8);
        std::vector<std::thread> pool;
        for (int w = 0; w < workers; w++) {
            // two frames share one transform, so every share starts on an even frame
            const int from = out.frames / 2 * w / workers * 2, to = w + 1 == workers ? out.frames : out.frames / 2 * (w + 1) / workers * 2;
            pool.emplace_back([&, from, to] { span(pcm, (long long) n, from, to, out.data.data()); });
        }
        for (auto & t : pool) t.join();
        const float top = *std::max_element(out.data.begin(), out.data.end()) - 8.0f;
        for (float & v : out.data) v = (std::max(v, top) + 4.0f) / 4.0f;
        return out;
    }

  private:
    std::vector<float>               window;
    std::vector<std::complex<float>> turn;
    std::vector<int>                 first;
    std::vector<std::vector<float>>  rows;

    static double to_mel(double hz) { return hz < 1000 ? hz * 3 / 200 : 15 + std::log(hz / 1000) * 27 / std::log(6.4); }
    static double to_hz(double mel) { return mel < 15 ? mel * 200 / 3 : 1000 * std::exp((mel - 15) * std::log(6.4) / 27); }

    static float at(const float * pcm, long long n, long long i) {
        if (i < 0) i = -i;
        if (i >= n) i = 2 * n - 2 - i;
        return i >= 0 && i < n ? pcm[i] : 0.0f;
    }

    void fft(const std::complex<float> * in, std::complex<float> * out, int n, int step) const {
        if (n == 1) {
            out[0] = in[0];
            return;
        }
        const int p = n % 2 == 0 ? 2 : 5, m = n / p;
        for (int j = 0; j < p; j++) fft(in + j * step, out + j * m, m, step * p);
        std::complex<float> part[5];
        for (int k = 0; k < m; k++) {
            for (int j = 0; j < p; j++) part[j] = out[j * m + k] * turn[(size_t) j * k * step];
            for (int q = 0; q < p; q++) {
                std::complex<float> sum = part[0];
                for (int j = 1; j < p; j++) sum += part[j] * turn[(size_t) j * q * (kFft / p) % kFft];
                out[q * m + k] = sum;
            }
        }
    }

    void row(const float * power, float * out) const {
        for (int b = 0; b < kMels; b++) {
            float sum = 0;
            for (size_t i = 0; i < rows[b].size(); i++) sum += rows[b][i] * power[first[b] + i];
            out[b] = std::log10(std::max(sum, 1e-10f));
        }
    }

    void span(const float * pcm, long long n, int from, int to, float * out) const {
        std::complex<float> in[kFft], spec[kFft];
        float               one[kBins], two[kBins];
        for (int f = from; f < to; f += 2) {
            const bool      pair = f + 1 < to;
            const long long base = (long long) f * kHop - kFft / 2;
            for (int i = 0; i < kFft; i++) in[i] = { at(pcm, n, base + i) * window[i], pair ? at(pcm, n, base + kHop + i) * window[i] : 0.0f };
            fft(in, spec, kFft, 1);
            for (int k = 0; k < kBins; k++) {
                const std::complex<float> a = spec[k], b = std::conj(spec[(kFft - k) % kFft]);
                one[k] = std::norm(a + b) / 4;
                two[k] = std::norm(a - b) / 4;
            }
            row(one, out + (size_t) f * kMels);
            if (pair) row(two, out + (size_t) (f + 1) * kMels);
        }
    }
};

}  // namespace runo::words
