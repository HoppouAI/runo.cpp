#include "sheetsage/mel.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <thread>

namespace yue2::sheetsage {

namespace {

// In place iterative radix-2 FFT, n must be a power of two.
void fft(std::vector<std::complex<float>> & a, const std::vector<std::complex<float>> & twiddle) {
    const size_t n = a.size();
    for (size_t i = 1, j = 0; i < n; i++) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) {
            j ^= bit;
        }
        j ^= bit;
        if (i < j) {
            std::swap(a[i], a[j]);
        }
    }
    for (size_t len = 2; len <= n; len <<= 1) {
        size_t step = n / len;
        for (size_t i = 0; i < n; i += len) {
            for (size_t k = 0; k < len / 2; k++) {
                std::complex<float> w = twiddle[k * step];
                std::complex<float> u = a[i + k];
                std::complex<float> v = a[i + k + len / 2] * w;
                a[i + k]              = u + v;
                a[i + k + len / 2]    = u - v;
            }
        }
    }
}

float reflect_sample(const std::vector<float> & x, int64_t index) {
    const int64_t n = (int64_t) x.size();
    if (index < 0) {
        index = -index;
    }
    if (index >= n) {
        index = 2 * (n - 1) - index;
    }
    return x[(size_t) std::max<int64_t>(0, std::min(n - 1, index))];
}

}  // namespace

std::vector<float> mel_features(const Model & model, const std::vector<float> & waveform, int * n_frames_out) {
    const Hparams & hp     = model.hparams();
    const int       n_fft  = hp.n_fft;
    const int       n_freq = n_fft / 2 + 1;
    const int       hop    = hp.hop_length;
    const int       pad    = n_fft / 2;
    // torchaudio centers frames and yields 1 + len / hop of them; MERT drops the last one
    const int n_frames = (int) (waveform.size() / (size_t) hop);
    *n_frames_out      = n_frames;
    std::vector<float> out((size_t) n_frames * hp.n_mels);

    std::vector<std::complex<float>> twiddle((size_t) n_fft / 2);
    for (int k = 0; k < n_fft / 2; k++) {
        double angle = -2.0 * 3.14159265358979323846 * k / n_fft;
        twiddle[(size_t) k] = { (float) cos(angle), (float) sin(angle) };
    }
    const int win_offset = (n_fft - hp.win_length) / 2;

    // every mel filter only touches a short band of bins
    std::vector<int> band_lo((size_t) hp.n_mels, n_freq), band_hi((size_t) hp.n_mels, 0);
    for (int k = 0; k < n_freq; k++) {
        for (int m = 0; m < hp.n_mels; m++) {
            if (model.mel_fb[(size_t) k * hp.n_mels + m] != 0.0f) {
                band_lo[(size_t) m] = std::min(band_lo[(size_t) m], k);
                band_hi[(size_t) m] = std::max(band_hi[(size_t) m], k + 1);
            }
        }
    }

    auto worker = [&](int begin, int end) {
        std::vector<std::complex<float>> frame((size_t) n_fft);
        std::vector<float>               power((size_t) n_freq);
        for (int f = begin; f < end; f++) {
            const int64_t start = (int64_t) f * hop - pad;
            std::fill(frame.begin(), frame.end(), std::complex<float>(0.0f, 0.0f));
            for (int i = 0; i < hp.win_length; i++) {
                frame[(size_t) (i + win_offset)] = reflect_sample(waveform, start + i + win_offset) * model.mel_window[(size_t) i];
            }
            fft(frame, twiddle);
            for (int k = 0; k < n_freq; k++) {
                power[(size_t) k] = std::norm(frame[(size_t) k]);
            }
            float * row = &out[(size_t) f * hp.n_mels];
            for (int m = 0; m < hp.n_mels; m++) {
                double acc = 0.0;
                for (int k = band_lo[(size_t) m]; k < band_hi[(size_t) m]; k++) {
                    acc += (double) power[(size_t) k] * model.mel_fb[(size_t) k * hp.n_mels + m];
                }
                float db = 10.0f * log10f(std::max((float) acc, 1e-10f));
                row[m]   = (db - model.mel_mean[(size_t) m]) / std::max(model.mel_std[(size_t) m], 1e-5f);
            }
        }
    };

    int n_threads = std::max(1u, std::min(std::thread::hardware_concurrency(), 16u));
    std::vector<std::thread> pool;
    int chunk = (n_frames + n_threads - 1) / n_threads;
    for (int t = 0; t < n_threads; t++) {
        int begin = t * chunk, end = std::min(n_frames, begin + chunk);
        if (begin < end) {
            pool.emplace_back(worker, begin, end);
        }
    }
    for (std::thread & th : pool) {
        th.join();
    }
    return out;
}

}  // namespace yue2::sheetsage
