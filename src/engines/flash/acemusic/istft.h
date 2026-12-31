#pragma once
// istft.h: inverse short-time Fourier transform of the audio decoder's spectrum
//
// The decoder predicts frames of a centred STFT (FFT 4096, hop 480, periodic Hann window)
// without the Nyquist bin. This reproduces torch.istft(center=True) as the reference calls
// it: inverse real FFT of each frame, window, overlap-add, division by the summed squared
// window, and removal of the first fft_size / 2 samples.

#include <algorithm>
#include <cmath>
#include <complex>
#include <thread>
#include <vector>

struct ISTFT {
    int                               fft_size;
    int                               hop;
    std::vector<double>               window;    // periodic Hann
    std::vector<std::complex<double>> twiddle;   // exp(+2 pi i k / fft_size), k < fft_size / 2
    std::vector<int>                  reversed;  // bit-reversal permutation
};

static ISTFT istft_new(int fft_size, int hop) {
    ISTFT s;
    s.fft_size = fft_size;
    s.hop      = hop;
    s.window.resize(fft_size);
    s.twiddle.resize(fft_size / 2);
    s.reversed.resize(fft_size);
    const double pi = std::acos(-1.0);
    for (int n = 0; n < fft_size; n++) {
        s.window[n] = 0.5 - 0.5 * std::cos(2.0 * pi * n / fft_size);
    }
    for (int k = 0; k < fft_size / 2; k++) {
        s.twiddle[k] = std::polar(1.0, 2.0 * pi * k / fft_size);
    }
    int bits = 0;
    while ((1 << bits) < fft_size) {
        bits++;
    }
    for (int n = 0; n < fft_size; n++) {
        int r = 0;
        for (int b = 0; b < bits; b++) {
            r |= ((n >> b) & 1) << (bits - 1 - b);
        }
        s.reversed[n] = r;
    }
    return s;
}

// In-place inverse FFT without the 1 / fft_size factor (radix 2, decimation in time).
static void istft_inverse_fft(const ISTFT & s, std::vector<std::complex<double>> & x) {
    const int n = s.fft_size;
    for (int i = 0; i < n; i++) {
        if (i < s.reversed[i]) {
            std::swap(x[i], x[s.reversed[i]]);
        }
    }
    for (int half = 1; half < n; half *= 2) {
        const int step = n / (2 * half);
        for (int start = 0; start < n; start += 2 * half) {
            for (int k = 0; k < half; k++) {
                const std::complex<double> odd = x[start + k + half] * s.twiddle[k * step];
                x[start + k + half]            = x[start + k] - odd;
                x[start + k]                   = x[start + k] + odd;
            }
        }
    }
}

// spectrum: [bins, frames, 2] with bins = fft_size / 2, the bin index fastest, then the
// frame, then real / imaginary. Writes `samples` values of the signal to out[i * stride].
static void istft_run(const ISTFT & s, const float * spectrum, int frames, int samples, float * out, int stride) {
    const int           n    = s.fft_size;
    const int           bins = n / 2;
    const float *       real = spectrum;
    const float *       imag = spectrum + (size_t) bins * frames;
    std::vector<double> sum((size_t) n + (size_t) s.hop * (frames - 1), 0.0);
    std::vector<double> envelope(sum.size(), 0.0);

    // every worker sums its own stretch of frames, the stretches only meet at their ends
    const int workers = std::max(1, std::min({ 8, (int) std::thread::hardware_concurrency(), (frames + 15) / 16 }));
    const int each    = ((frames + workers - 1) / workers + 1) & ~1;
    std::vector<std::vector<double>> parts(workers);
    auto work = [&](int worker) {
        const int from = std::min(frames, worker * each), upto = std::min(frames, from + each);
        if (from == upto) {
            return;
        }
        std::vector<double> & part = parts[worker];
        part.assign((size_t) n + (size_t) s.hop * (upto - from - 1), 0.0);
        std::vector<std::complex<double>> frame(n);
        const std::vector<float>          none(bins, 0.0f);
        // two frames per fft, one comes out as the real part and the other as the imaginary part
        for (int t = from; t < upto; t += 2) {
            const bool    both = t + 1 < upto;
            const float * re   = real + (size_t) t * bins;
            const float * im   = imag + (size_t) t * bins;
            const float * re2  = both ? re + bins : none.data();
            const float * im2  = both ? im + bins : none.data();
            // Hermitian extension of the one-sided spectrum; the Nyquist bin is zero.
            frame[0]           = std::complex<double>(re[0], re2[0]);
            frame[bins]        = 0.0;
            for (int k = 1; k < bins; k++) {
                const double a = re[k], b = im[k], c = re2[k], d = im2[k];
                frame[k]     = std::complex<double>(a - d, b + c);
                frame[n - k] = std::complex<double>(a + d, c - b);
            }
            istft_inverse_fft(s, frame);
            double * dst = part.data() + (size_t) (t - from) * s.hop;
            for (int i = 0; i < n; i++) {
                dst[i] += frame[i].real() / n * s.window[i];
            }
            dst += s.hop;
            for (int i = 0; both && i < n; i++) {
                dst[i] += frame[i].imag() / n * s.window[i];
            }
        }
    };
    std::vector<std::thread> pool;
    for (int w = 1; w < workers; w++) {
        pool.emplace_back(work, w);
    }
    work(0);
    for (std::thread & t : pool) {
        t.join();
    }
    for (int w = 0; w < workers; w++) {
        double * target = sum.data() + (size_t) std::min(frames, w * each) * s.hop;
        for (size_t i = 0; i < parts[w].size(); i++) {
            target[i] += parts[w][i];
        }
    }
    std::vector<double> squared(n);
    for (int i = 0; i < n; i++) {
        squared[i] = s.window[i] * s.window[i];
    }
    for (int t = 0; t < frames; t++) {
        double * weighted = envelope.data() + (size_t) t * s.hop;
        for (int i = 0; i < n; i++) {
            weighted[i] += squared[i];
        }
    }
    const double * centred = sum.data() + n / 2;
    const double * weight  = envelope.data() + n / 2;
    for (int i = 0; i < samples; i++) {
        out[(size_t) i * stride] = (float) (centred[i] / weight[i]);
    }
}
