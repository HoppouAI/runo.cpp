// hsvc signal code that stays on the cpu: fft, stft, resampling and the harmonic plus noise source
#pragma once

#include "fast-dot.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <thread>
#include <utility>
#include <vector>

namespace hsvc {

constexpr double kPi = 3.14159265358979323846;

// lower it on a thread that shares the cpu with others doing the same
inline thread_local int most_threads = 16;

template <class Fn> void parallel_for(int n, Fn fn, int least = 1) {
    int threads = std::max(1, std::min(most_threads, (int) std::thread::hardware_concurrency() / 2));
    threads     = std::min(threads, std::max(1, n / std::max(1, least)));
    std::vector<std::thread> pool;
    for (int t = 1; t < threads; t++) pool.emplace_back([=] { fn((int) ((int64_t) n * t / threads), (int) ((int64_t) n * (t + 1) / threads)); });
    fn(0, n / threads);
    for (auto & t : pool) t.join();
}

struct Cpx {
    float re, im;
};

inline Cpx operator+(Cpx a, Cpx b) { return { a.re + b.re, a.im + b.im }; }
inline Cpx operator-(Cpx a, Cpx b) { return { a.re - b.re, a.im - b.im }; }
inline Cpx operator*(Cpx a, Cpx b) { return { a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re }; }

// forward fft for sizes made of 2, 3 and 5
struct Fft {
    int              n;
    std::vector<int> factors;
    std::vector<Cpx> tw;

    explicit Fft(int size) : n(size) {
        int left = size;
        for (int p : { 4, 2, 3, 5 })
            while (left % p == 0) {
                factors.push_back(p);
                left /= p;
            }
        for (int i = 0; i < size; i++) tw.push_back({ (float) std::cos(-2 * kPi * i / size), (float) std::sin(-2 * kPi * i / size) });
    }

    void run(const Cpx * in, Cpx * out) const { step(in, out, 1, 0, n); }

  private:
    void step(const Cpx * in, Cpx * out, int stride, size_t level, int size) const {
        if (size == 1) {
            out[0] = in[0];
            return;
        }
        const int p = factors[level], m = size / p;
        for (int k = 0; k < p; k++) step(in + (size_t) k * stride, out + (size_t) k * m, stride * p, level + 1, m);
        if (p == 2) {
            for (int i = 0; i < m; i++) {
                const Cpx a = out[i], b = out[i + m] * tw[(size_t) i * stride];
                out[i]      = a + b;
                out[i + m]  = a - b;
            }
        } else if (p == 4) {
            for (int i = 0; i < m; i++) {
                const Cpx a = out[i], b = out[i + m] * tw[(size_t) i * stride], c = out[i + 2 * m] * tw[(size_t) i * stride * 2], d = out[i + 3 * m] * tw[(size_t) i * stride * 3];
                const Cpx s = a + c, t = a - c, u = b + d, v = b - d;
                out[i]         = s + u;
                out[i + m]     = { t.re + v.im, t.im - v.re };
                out[i + 2 * m] = s - u;
                out[i + 3 * m] = { t.re - v.im, t.im + v.re };
            }
        } else {
            Cpx x[5];
            for (int i = 0; i < m; i++) {
                for (int k = 0; k < p; k++) x[k] = out[i + k * m];
                for (int q = 0; q < p; q++) {
                    Cpx       sum = x[0];
                    const int at  = (i + q * m) * stride;
                    for (int k = 1; k < p; k++) sum = sum + x[k] * tw[(size_t) ((int64_t) at * k % n)];
                    out[i + q * m] = sum;
                }
            }
        }
    }
};

inline Cpx unit_turn(int64_t k, int size) { return { (float) std::cos(-2 * kPi * (double) k / size), (float) std::sin(-2 * kPi * (double) k / size) }; }

// complex fft for sizes that are a power of two, real and imaginary parts apart so the compiler can vectorize the inner loops
class SplitFft {
  public:
    int n;

    explicit SplitFft(int size) : n(size) {
        for (int len = n; len >= 4; len /= 4)
            for (int p = 0; p < len / 4; p++)
                for (int k = 1; k < 4; k++) turns_.push_back(unit_turn(p * k, len));
    }

    // a goes in, b is room for as much, both get overwritten and a points at the result after, several go at once when their samples take turns
    void run(float *& ar, float *& ai, float *& br, float *& bi, int several = 1) const {
        const Cpx * w   = turns_.data();
        int         len = n, s = several;
        for (; len >= 4; len /= 4, s *= 4) {
            const int m = len / 4;
            for (int p = 0; p < m; p++, w += 3) quarter(ar + s * p, ai + s * p, br + s * 4 * p, bi + s * 4 * p, s * m, s, w, several > 1);
            std::swap(ar, br);
            std::swap(ai, bi);
        }
        if (len == 2) {
            for (int q = 0; q < s; q++) {
                br[q]     = ar[q] + ar[q + s];
                bi[q]     = ai[q] + ai[q + s];
                br[q + s] = ar[q] - ar[q + s];
                bi[q + s] = ai[q] - ai[q + s];
            }
            std::swap(ar, br);
            std::swap(ai, bi);
        }
    }

  private:
    std::vector<Cpx> turns_;

    static void quarter(const float * __restrict xr, const float * __restrict xi, float * __restrict yr, float * __restrict yi, int gap, int s, const Cpx * w, bool wide) {
        const float w1r = w[0].re, w1i = w[0].im, w2r = w[1].re, w2i = w[1].im, w3r = w[2].re, w3i = w[2].im;
        int         q0  = 0;
#ifdef HSVC_AVX2
        if (wide && has_fast_dot()) q0 = quarter_avx2(xr, xi, yr, yi, gap, s, &w[0].re);
#endif
        for (int q = q0; q < s; q++) {
            const float sr = xr[q] + xr[q + 2 * gap], si = xi[q] + xi[q + 2 * gap], tr = xr[q] - xr[q + 2 * gap], ti = xi[q] - xi[q + 2 * gap];
            const float ur = xr[q + gap] + xr[q + 3 * gap], ui = xi[q + gap] + xi[q + 3 * gap], vr = xr[q + gap] - xr[q + 3 * gap], vi = xi[q + gap] - xi[q + 3 * gap];
            const float br = tr + vi, bi = ti - vr, cr = sr - ur, ci = si - ui, dr = tr - vi, di = ti + vr;
            yr[q]         = sr + ur;
            yi[q]         = si + ui;
            yr[q + s]     = br * w1r - bi * w1i;
            yi[q + s]     = br * w1i + bi * w1r;
            yr[q + 2 * s] = cr * w2r - ci * w2i;
            yi[q + 2 * s] = cr * w2i + ci * w2r;
            yr[q + 3 * s] = dr * w3r - di * w3i;
            yi[q + 3 * s] = dr * w3i + di * w3r;
        }
    }
};

// power spectrum of real frames for sizes that are a power of two
class PowerFft {
  public:
    int n;

    explicit PowerFft(int size) : n(size), half_(size / 2), fft_(size / 2) {
        for (int k = 0; k <= half_; k++) split_.push_back(unit_turn(k, n));
    }

    static constexpr int kSeveral = 8;

    // kSeveral frames at once, x and power have them taking turns, [n][kSeveral] and [n/2+1][kSeveral]
    void run_several(const float * x, std::vector<float> & work, float * power) const {
        constexpr int S = kSeveral;
        const int     h = half_;
        work.resize((size_t) h * 4 * S);
        float *ar = work.data(), *ai = ar + (size_t) h * S, *br = ai + (size_t) h * S, *bi = br + (size_t) h * S;
        for (int i = 0; i < h; i++) {
            std::copy_n(x + (size_t) 2 * i * S, S, ar + (size_t) i * S);
            std::copy_n(x + (size_t) (2 * i + 1) * S, S, ai + (size_t) i * S);
        }
        fft_.run(ar, ai, br, bi, S);
        for (int k = 0; k <= h; k++) {
            const size_t a = (size_t) (k == h ? 0 : k) * S, b = (size_t) (k == 0 ? 0 : h - k) * S;
            const Cpx    t = split_[k];
            float *      p = power + (size_t) k * S;
            for (int j = 0; j < S; j++) {
                const float er = ar[a + j] + ar[b + j], ei = ai[a + j] - ai[b + j], dr = ar[a + j] - ar[b + j], di = ai[a + j] + ai[b + j];
                const float re = 0.5f * (er + t.re * di + t.im * dr), im = 0.5f * (ei + t.im * di - t.re * dr);
                p[j]           = re * re + im * im;
            }
        }
    }

    // work keeps its memory between frames, power gets bins 0..n/2
    void run(const float * x, std::vector<float> & work, float * power) const {
        const int h = half_;
        work.resize((size_t) h * 4);
        float *ar = work.data(), *ai = ar + h, *br = ai + h, *bi = br + h;
        for (int i = 0; i < h; i++) {
            ar[i] = x[2 * i];
            ai[i] = x[2 * i + 1];
        }
        fft_.run(ar, ai, br, bi);
        for (int k = 0; k <= h; k++) {
            const int   a = k == h ? 0 : k, b = k == 0 ? 0 : h - k;
            const float er = ar[a] + ar[b], ei = ai[a] - ai[b], dr = ar[a] - ar[b], di = ai[a] + ai[b];
            const Cpx   t  = split_[k];
            const float re = 0.5f * (er + t.re * di + t.im * dr), im = 0.5f * (ei + t.im * di - t.re * dr);
            power[k]       = re * re + im * im;
        }
    }

  private:
    int              half_;
    SplitFft         fft_;
    std::vector<Cpx> split_;
};

inline std::vector<float> hann(int n) {
    std::vector<float> w(n);
    for (int i = 0; i < n; i++) w[i] = (float) (0.5 - 0.5 * std::cos(2 * kPi * i / n));
    return w;
}

// two real frames through one complex fft, a and b get bins 0..n/2
inline void fft_pair(const Fft & fft, std::vector<Cpx> & in, std::vector<Cpx> & out, Cpx * a, Cpx * b) {
    fft.run(in.data(), out.data());
    const int n = fft.n;
    for (int k = 0; k <= n / 2; k++) {
        const Cpx x = out[k], y = out[(n - k) % n];
        a[k] = { 0.5f * (x.re + y.re), 0.5f * (x.im - y.im) };
        if (b) b[k] = { 0.5f * (x.im + y.im), 0.5f * (y.re - x.re) };
    }
}

// centered stft with reflected edges, as torch.stft does it, out is [frames][n/2+1]
struct Stft {
    Fft                fft;
    int                hop, win;
    std::vector<float> window;

    Stft(int n, int hop_, int win_) : fft(n), hop(hop_), win(win_), window(hann(win_)) {}

    int bins() const { return fft.n / 2 + 1; }
    int frames(size_t samples) const { return (int) (samples / hop) + 1; }

    void forward(const float * a, const float * b, size_t samples, Cpx * sa, Cpx * sb) const {
        const int n = fft.n, off = (n - win) / 2;
        parallel_for(frames(samples), [&, n, off](int f0, int f1) {
            std::vector<Cpx> in(n), out(n);
            for (int f = f0; f < f1; f++) {
                std::fill(in.begin(), in.end(), Cpx{ 0, 0 });
                for (int i = 0; i < win; i++) {
                    int64_t at = (int64_t) f * hop - n / 2 + off + i;
                    if (at < 0) at = -at;
                    if (at >= (int64_t) samples) at = 2 * ((int64_t) samples - 1) - at;
                    if (at < 0 || at >= (int64_t) samples) continue;
                    in[off + i] = { a[at] * window[i], b ? b[at] * window[i] : 0.0f };
                }
                fft_pair(fft, in, out, sa + (size_t) f * bins(), b ? sb + (size_t) f * bins() : nullptr);
            }
        }, 8);
    }

    // re and im are [frames][n/2+1]
    std::vector<float> inverse(const float * re, const float * im, int count, size_t samples) const {
        const int          n = fft.n, off = (n - win) / 2, nb = bins();
        std::vector<float> chunk((size_t) count * win);
        parallel_for((count + 1) / 2, [&, n, off, nb](int p0, int p1) {
            std::vector<Cpx> in(n), out(n);
            for (int p = p0; p < p1; p++) {
                const int   f = p * 2;
                const bool  two = f + 1 < count;
                const float *ar = re + (size_t) f * nb, *ai = im + (size_t) f * nb, *br = ar + nb, *bi = ai + nb;
                // conjugate in and out turns the forward fft into the inverse one
                for (int k = 0; k <= n / 2; k++) {
                    const bool edge = k == 0 || k == n / 2;
                    const float xr = ar[k], xi = edge ? 0.0f : ai[k], yr = two ? br[k] : 0.0f, yi = two && !edge ? bi[k] : 0.0f;
                    in[k] = { xr - yi, -(xi + yr) };
                    if (!edge) in[n - k] = { xr + yi, -(yr - xi) };
                }
                fft.run(in.data(), out.data());
                for (int i = 0; i < win; i++) {
                    chunk[(size_t) f * win + i] = out[off + i].re * window[i] / (float) n;
                    if (two) chunk[(size_t) (f + 1) * win + i] = -out[off + i].im * window[i] / (float) n;
                }
            }
        }, 8);
        std::vector<float> sum(samples, 0.0f), env(samples, 0.0f);
        for (int f = 0; f < count; f++) {
            const int64_t at = (int64_t) f * hop - n / 2 + off;
            for (int i = 0; i < win; i++) {
                if (at + i < 0 || at + i >= (int64_t) samples) continue;
                sum[at + i] += chunk[(size_t) f * win + i];
                env[at + i] += window[i] * window[i];
            }
        }
        for (size_t i = 0; i < samples; i++) sum[i] = env[i] > 1e-11f ? sum[i] / env[i] : 0.0f;
        return sum;
    }
};

// kaiser windowed sinc, flat to 0.91 of the lower nyquist and down 120 dB at it
inline std::vector<float> resample_table(int up, double ratio, int half) {
    const double beta = 0.1102 * (120.0 - 8.7), cut = 0.9565 * ratio;
    const int    taps = 2 * half;
    auto         i0   = [](double v) {
        double s = 1, t = 1;
        for (int k = 1; k < 60 && t > s * 1e-17; k++) s += t *= v * v / 4 / k / k;
        return s;
    };
    std::vector<float> table((size_t) up * taps);
    parallel_for(up, [&](int p0, int p1) {
        for (int p = p0; p < p1; p++) {
            double sum = 0;
            std::vector<double> h(taps);
            for (int t = 0; t < taps; t++) {
                const double d = (double) p / up + half - 1 - t, r = d / half;
                h[t] = (std::fabs(d) < 1e-12 ? cut : std::sin(kPi * cut * d) / (kPi * d)) * (std::fabs(r) >= 1 ? 0.0 : i0(beta * std::sqrt(1 - r * r)));
                sum += h[t];
            }
            for (int t = 0; t < taps; t++) table[(size_t) p * taps + t] = (float) (h[t] / sum);
        }
    });
    return table;
}

inline std::vector<float> resample(const std::vector<float> & x, int from, int to) {
    if (from == to || x.empty()) return x;
    const int    g = std::gcd(from, to), up = to / g, down = from / g;
    const double ratio = std::min(1.0, (double) to / from);
    const int    half = (int) std::ceil(92.0 / ratio), taps = 2 * half;

    // a table takes longer to make than to use, so the small ones for usual rates stay
    using Table = std::shared_ptr<const std::vector<float>>;
    static std::mutex                           mu;
    static std::map<std::pair<int, int>, Table> known;
    Table                                       kept;
    {
        std::lock_guard<std::mutex> lock(mu);
        const auto                  hit = known.find({ up, down });
        if (hit != known.end()) kept = hit->second;
    }
    if (!kept) {
        kept = std::make_shared<const std::vector<float>>(resample_table(up, ratio, half));
        std::lock_guard<std::mutex> lock(mu);
        if (kept->size() < ((size_t) 1 << 20) && known.size() < 16) known[{ up, down }] = kept;
    }
    const std::vector<float> & table = *kept;
    std::vector<float> out((size_t) std::llround((double) x.size() * to / from));
    parallel_for((int) out.size(), [&](int i0_, int i1) {
        // counted along, two divisions a sample cost more than the taps on older cpus
        const int whole = down / up, part = down % up;
        int64_t   base  = (int64_t) i0_ * down / up - half + 1;
        int       phase = (int) ((int64_t) i0_ * down % up);
        for (int i = i0_; i < i1; i++, base += whole, phase += part) {
            if (phase >= up) {
                phase -= up;
                base++;
            }
            const float * h = table.data() + (size_t) phase * taps;
            if (base >= 0 && base + taps <= (int64_t) x.size()) {
                out[i] = dot(x.data() + base, h, taps);
                continue;
            }
            float sum = 0;
            for (int t = 0; t < taps; t++)
                if (base + t >= 0 && base + t < (int64_t) x.size()) sum += x[base + t] * h[t];
            out[i] = sum;
        }
    }, 65536);
    return out;
}

// torch interpolate, linear without aligned corners
inline std::vector<float> stretch(const float * x, int n, int size) {
    std::vector<float> out(size);
    const double       step = (double) n / size;
    for (int i = 0; i < size; i++) {
        const double at = std::max(0.0, (i + 0.5) * step - 0.5);
        const int    a  = std::min((int) at, n - 1), b = std::min(a + 1, n - 1);
        const float  w  = (float) (at - a);
        out[i]          = x[a] * (1.0f - w) + x[b] * w;
    }
    return out;
}

// sum of cos(k x + phase) for k from first to last
inline float cosine_sum(float x, float phase, float first, float last) {
    const float two = (float) (2 * kPi), count = std::max(0.0f, last - first + 1.0f);
    const float wrap = x - two * std::floor(x / two + 0.5f), half = std::sin(0.5f * wrap);
    const float body = std::fabs(half) < 1e-6f ? count : std::sin(0.5f * count * wrap) / half;
    return body * std::cos(0.5f * (first + last) * wrap + phase);
}

// harmonics up to top hz with a raised cosine over the last 800, turns is the phase in cycles
inline float pulse(double turns, float f0, const float * phases, int classes, float top_hz) {
    const float two = (float) (2 * kPi), taper = 800.0f, start = top_hz - taper;
    const float f = std::max(35.0f, f0), slope = (float) kPi * classes * f / taper;
    const double c = classes * turns;
    const float  x = two * (float) (c - std::floor(c));
    float        sum = 0;
    for (int i = 0; i < classes; i++) {
        const double t     = i * turns;
        const float  phase = two * (float) (t - std::floor(t)) + phases[i], first = i == 0 ? 1.0f : 0.0f;
        const float  flat = std::floor((start / f - i) / classes), top = std::ceil((top_hz / f - i) / classes) - 1.0f;
        const float  offset = (float) kPi * (i * f - start) / taper, fade = std::max(flat + 1.0f, first);
        sum += cosine_sum(x, phase, first, flat) + 0.5f * cosine_sum(x, phase, fade, top);
        sum += 0.25f * (cosine_sum(x + slope, phase + offset, fade, top) + cosine_sum(x - slope, phase - offset, fade, top));
    }
    return sum / std::sqrt(0.5f * std::max(1.0f, top_hz / f - 0.5f)) * 0.25f;
}

// unvoiced frames borrow the pitch next to them so the oscillator never sweeps
inline std::vector<float> source_pitch(const std::vector<float> & f0) {
    const int          n = (int) f0.size();
    std::vector<float> out(n);
    auto               voiced = [&](int i) { return i >= 0 && i < n && f0[i] > 1.0f; };
    auto               value  = [&](int i) { return std::clamp(f0[i], 35.0f, 2400.0f); };
    for (int i = 0; i < n; i++) {
        const bool l = voiced(i - 1), r = voiced(i + 1);
        out[i] = voiced(i) ? value(i) : l && r ? 0.5f * (value(i - 1) + value(i + 1)) : r ? value(i + 1) : l ? value(i - 1) : 150.0f;
    }
    return out;
}

struct Source {
    std::vector<float> harm[2], noise[3];
};

// pitch and noise are at 48 kHz, gate and silence at 100 Hz, turns is the phase before the first sample
inline Source make_source(const std::vector<float> & pitch, const float * noise, const std::vector<float> & gate, const std::vector<float> & silence, double turns, float top_hz) {
    static const float scatter[7] = { 0.0f, 2.39996f, 4.79993f, 0.91671f, 3.31667f, 5.71664f, 1.83342f }, aligned = 0.0f;
    const int                n = (int) pitch.size();
    const std::vector<float> g = stretch(gate.data(), (int) gate.size(), n), s = stretch(silence.data(), (int) silence.size(), n);
    std::vector<double>      phase(n);
    double                   at = turns;
    for (int i = 0; i < n; i++) {
        at += (double) pitch[i] / 48000.0;
        at -= std::floor(at);
        phase[i] = at;
    }
    Source out;
    for (auto & v : out.harm) v.resize(n);
    for (auto & v : out.noise) v.resize(n);
    parallel_for(n, [&](int a, int b) {
        for (int i = a; i < b; i++) {
            const float white = noise[i] * 0.25f * s[i], theta = (float) (2 * kPi * phase[i]);
            // the pulses are the slow part and silent stretches do not need them
            out.harm[0][i]  = g[i] > 0 ? pulse(phase[i], pitch[i], &aligned, 1, top_hz) * g[i] : 0.0f;
            out.harm[1][i]  = g[i] > 0 ? pulse(phase[i], pitch[i], scatter, 7, top_hz) * g[i] : 0.0f;
            out.noise[0][i] = white;
            out.noise[1][i] = white * std::cos(theta) * g[i];
            out.noise[2][i] = white * std::sin(theta) * g[i];
        }
    }, 4096);
    return out;
}

}  // namespace hsvc
