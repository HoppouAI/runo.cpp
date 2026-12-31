#pragma once
// vr-spec.h: the 4 band spectrogram uvr's vr networks listen to, and the way back to audio while more is still coming

#include <algorithm>
#include <cmath>
#include <complex>
#include <vector>

#include "bs-roformer.h"

struct VRBand {
    int sr, hop, n_fft, from, to, hp_start, hp_stop, lp_start, lp_stop;
};

// any size made of 2, 3 and 5
struct VRFFT {
    typedef std::complex<float> cf;

    int              n = 0;
    std::vector<cf>  tw;
    std::vector<int> radix;

    void init(int size) {
        n = size;
        tw.resize(n);
        for (int i = 0; i < n; i++) {
            const double a = -2.0 * 3.14159265358979323846 * i / n;
            tw[i]          = { (float) cos(a), (float) sin(a) };
        }
        for (int r : { 5, 3, 2 }) {
            while (size % r == 0) {
                radix.push_back(r);
                size /= r;
            }
        }
    }

    void forward(const cf * in, cf * out) const { step(in, out, n, 1, 0); }

  private:
    void step(const cf * in, cf * out, int size, int stride, size_t level) const {
        if (size == 1) {
            out[0] = in[0];
            return;
        }
        const int r = radix[level], m = size / r;
        for (int i = 0; i < r; i++) {
            step(in + i * stride, out + i * m, m, stride * r, level + 1);
        }
        if (r == 2) {
            for (int k = 0; k < m; k++) {
                const cf a = out[k], b = mul(out[k + m], tw[k * stride]);
                out[k]     = a + b;
                out[k + m] = a - b;
            }
            return;
        }
        for (int k = 0; k < m; k++) {
            cf v[5];
            for (int j = 0; j < r; j++) {
                v[j] = mul(out[k + j * m], tw[j * k * stride]);
            }
            for (int q = 0; q < r; q++) {
                cf sum = v[0];
                for (int j = 1; j < r; j++) {
                    sum += mul(v[j], tw[(j * q % r) * (n / r)]);
                }
                out[k + q * m] = sum;
            }
        }
    }

    // the operator of std::complex also checks for nan, which costs a lot here
    static cf mul(cf a, cf b) { return { a.real() * b.real() - a.imag() * b.imag(), a.real() * b.imag() + a.imag() * b.real() }; }
};

struct VRSpec {
    int                             bins = 0;
    std::vector<VRBand>             bands;
    std::vector<int>                offset;
    std::vector<std::vector<float>> window, gain;  // gain shapes a band on the way back so they add up
    std::vector<VRFFT>              fft;
    std::vector<float>              pre;
    std::vector<float>              down3, down2, up3, up2;

    bool init(const std::vector<VRBand> & b, int n_bins, int pre_start, int pre_stop, std::vector<float> d3, std::vector<float> d2,
              std::vector<float> u3, std::vector<float> u2) {
        bands = b;
        bins  = n_bins;
        down3 = std::move(d3);
        down2 = std::move(d2);
        up3   = std::move(u3);
        up2   = std::move(u2);
        const int rates[4] = { 7350, 7350, 14700, 44100 };
        int       sum      = 0;
        fft.resize(4);
        for (int d = 0; d < 4; d++) {
            const VRBand & x = bands[d];
            if (x.sr != rates[d] || x.hop * (44100 / x.sr) != 480 || x.n_fft < 2 * x.hop || x.to > x.n_fft / 2 + 1 || x.from >= x.to) {
                return false;
            }
            offset.push_back(sum);
            sum += x.to - x.from;
            fft[d].init(x.n_fft);
            std::vector<float> w(x.n_fft), g(x.n_fft / 2 + 1, 1.0f);
            for (int i = 0; i < x.n_fft; i++) {
                w[i] = (float) (0.5 - 0.5 * cos(2.0 * 3.14159265358979323846 * i / x.n_fft));
            }
            for (int k = 0; k < (int) g.size(); k++) {
                if (d > 0) {
                    g[k] *= ramp(k - x.hp_stop, x.hp_start - x.hp_stop + 1);
                }
                if (d < 3) {
                    g[k] *= 1.0f - ramp(k - x.lp_start + 1, x.lp_stop - x.lp_start);
                }
            }
            window.push_back(std::move(w));
            gain.push_back(std::move(g));
        }
        for (int k = 0; k < bins; k++) {
            pre.push_back(1.0f - ramp(k - pre_start + 1, pre_stop - pre_start));
        }
        return sum == bins && bins % 32 == 0 && down3.size() == 61 && up3.size() == 61 && down2.size() == 41 && up2.size() == 41;
    }

  private:
    static float ramp(int at, int size) { return (std::min)(1.0f, (std::max)(0.0f, (float) at / (float) size)); }
};

// one song on its way through the network
struct VRSong {
    typedef std::complex<float> cf;

    const VRSpec &     s;
    int                frames = 0, length = 0;
    std::vector<float> taken[2];  // 44.1k, what the network takes off

    VRSong(const VRSpec & spec, const float * mix, int L) : s(spec) {
        // whole hops with one to spare, so the last frames reach past the end
        length = ((L + 479) / 480 + 1) * 480;
        frames = length / 480 + 1;
        for (int ch = 0; ch < 2; ch++) {
            wave[3][ch].assign(length, 0.0f);
            std::copy_n(mix + (size_t) ch * L, L, wave[3][ch].begin());
            wave[2][ch] = shrink(wave[3][ch], 3, s.down3);
            wave[1][ch] = shrink(wave[2][ch], 2, s.down2);
            taken[ch].assign(length, 0.0f);
        }
        for (int d = 0; d < 4; d++) {
            const size_t n = (size_t) (frames - 1) * s.bands[d].hop + s.bands[d].n_fft;
            for (int ch = 0; ch < 2; ch++) {
                back[d][ch].assign(n, 0.0f);
            }
            env[d].assign(n, 0.0f);
            for (int t = 0; t < frames; t++) {
                for (int i = 0; i < s.bands[d].n_fft; i++) {
                    env[d][(size_t) t * s.bands[d].hop + i] += s.window[d][i] * s.window[d][i];
                }
            }
        }
        for (int ch = 0; ch < 2; ch++) {
            mid[0][ch].assign(length / 6, 0.0f);
            mid[1][ch].assign(length / 3, 0.0f);
        }
    }

    float loudest() const {
        std::vector<float> top((size_t) frames, 0.0f);
        bsr_parallel(frames, [&](int t0, int t1) {
            std::vector<cf> x((size_t) 2 * s.bins);
            for (int t = t0; t < t1; t++) {
                frame(t, x.data());
                float best = 0.0f;
                for (const cf & v : x) {
                    best = (std::max)(best, std::norm(v));
                }
                top[t] = best;
            }
        });
        return std::sqrt(*std::max_element(top.begin(), top.end()));
    }

    // [channel][bin][frame], frames outside the song stay 0
    void magnitudes(int from, int count, float scale, float * out) const {
        bsr_parallel(count, [&](int t0, int t1) {
            std::vector<cf> x((size_t) 2 * s.bins);
            for (int t = t0; t < t1; t++) {
                if (from + t < 0 || from + t >= frames) {
                    continue;
                }
                frame(from + t, x.data());
                for (int k = 0; k < 2 * s.bins; k++) {
                    out[(size_t) k * count + t] = std::sqrt(std::norm(x[k])) * scale;
                }
            }
        });
    }

    // adds what the masks take off frames [from, to), masks are [window][channel][bin][keep]
    void take(int from, int to, int keep, const float * masks) {
        const int                       count = to - from;
        std::vector<std::vector<float>> parts[4];
        for (auto & p : parts) {
            p.resize(count);
        }
        bsr_parallel(count, [&](int t0, int t1) {
            std::vector<cf> x((size_t) 2 * s.bins), in, y;
            for (int i = t0; i < t1; i++) {
                frame(from + i, x.data());
                const float * mask = masks + (size_t) (i / keep) * 2 * s.bins * keep + i % keep;
                for (int k = 0; k < 2 * s.bins; k++) {
                    // uvr's own setting of 5, a little less below the first crossover
                    x[k] *= 1.0f - std::pow(mask[(size_t) k * keep], k % s.bins < s.bands[0].to ? 1.0f + 0.1f / 3.0f : 1.1f);
                }
                for (int d = 0; d < 4; d++) {
                    const VRBand & b = s.bands[d];
                    const int      n = b.n_fft;
                    in.assign(n, cf(0.0f, 0.0f));
                    y.resize(n);
                    for (int k = b.from; k < b.to; k++) {
                        const cf l = x[(size_t) s.offset[d] + k - b.from] * s.gain[d][k], r = x[(size_t) s.bins + s.offset[d] + k - b.from] * s.gain[d][k];
                        // both channels at once as left + i right, conjugated so the forward transform inverts it
                        const bool edge = k == 0 || k == n / 2;
                        const cf   a(l.real(), edge ? 0.0f : l.imag()), c(r.real(), edge ? 0.0f : r.imag());
                        in[k] = std::conj(cf(a.real() - c.imag(), a.imag() + c.real()));
                        if (!edge) {
                            in[n - k] = std::conj(cf(a.real() + c.imag(), c.real() - a.imag()));
                        }
                    }
                    s.fft[d].forward(in.data(), y.data());
                    std::vector<float> & p = parts[d][i];
                    p.resize((size_t) 2 * n);
                    for (int k = 0; k < n; k++) {
                        const float w = s.window[d][k] / (float) n;
                        p[k]          = y[k].real() * w;
                        p[n + k]      = -y[k].imag() * w;
                    }
                }
            }
        });
        for (int d = 0; d < 4; d++) {
            const int n = s.bands[d].n_fft;
            for (int i = 0; i < count; i++) {
                const size_t at = (size_t) (from + i) * s.bands[d].hop;
                for (int ch = 0; ch < 2; ch++) {
                    for (int k = 0; k < n; k++) {
                        back[d][ch][at + k] += parts[d][i][(size_t) ch * n + k];
                    }
                }
            }
        }
    }

    // turns every sample no later frame can touch into audio and says how many there are at 44.1k
    int settle(int to) {
        const bool end    = to >= frames;
        const int  reach  = (int) s.up2.size() / 2 / 2 + 1, reach3 = (int) s.up3.size() / 2 / 3 + 1;
        auto       closed = [&](int d) {
            return end ? length / (44100 / s.bands[d].sr) : (std::max)(0, to * s.bands[d].hop - s.bands[d].n_fft / 2);
        };
        const int a = (std::min)(closed(0), closed(1));
        const int b = end ? length / 3 : (std::max)(0, (std::min)(closed(2), (a - reach) * 2));
        const int c = end ? length : (std::max)(0, (std::min)(closed(3), (b - reach3) * 3));
        for (int ch = 0; ch < 2; ch++) {
            for (int i = done[0]; i < a; i++) {
                mid[0][ch][i] = band(0, ch, i) + band(1, ch, i);
            }
            for (int i = done[1]; i < b; i++) {
                mid[1][ch][i] = grown(mid[0][ch], i, 2, s.up2) + band(2, ch, i);
            }
            for (int i = done[2]; i < c; i++) {
                taken[ch][i] = grown(mid[1][ch], i, 3, s.up3) + band(3, ch, i);
            }
        }
        done[0] = (std::max)(done[0], a);
        done[1] = (std::max)(done[1], b);
        done[2] = (std::max)(done[2], c);
        return done[2];
    }

  private:
    std::vector<float> wave[4][2];  // 0 is unused, the two low bands share a rate
    std::vector<float> back[4][2], env[4], mid[2][2];
    int                done[3] = { 0, 0, 0 };

    float band(int d, int ch, int i) const {
        const size_t at = (size_t) i + s.bands[d].n_fft / 2;
        return env[d][at] > 1e-11f ? back[d][ch][at] / env[d][at] : 0.0f;
    }

    static std::vector<float> shrink(const std::vector<float> & x, int by, const std::vector<float> & taps) {
        const int          n = (int) x.size() / by, len = (int) taps.size(), half = len / 2;
        std::vector<float> y(n);
        bsr_parallel(n, [&](int a, int b) {
            for (int i = a; i < b; i++) {
                float sum = 0.0f;
                for (int j = 0; j < len; j++) {
                    const int p = i * by + half - j;
                    sum += p >= 0 && p < (int) x.size() ? taps[j] * x[p] : 0.0f;
                }
                y[i] = sum;
            }
        });
        return y;
    }

    static float grown(const std::vector<float> & x, int i, int by, const std::vector<float> & taps) {
        const int len = (int) taps.size(), top = i + len / 2;
        float     sum = 0.0f;
        for (int p = top / by; p >= 0 && top - p * by < len; p--) {
            sum += p < (int) x.size() ? taps[top - p * by] * x[p] : 0.0f;
        }
        return sum;
    }

    // [channel][bin] of the joined bands
    void frame(int t, cf * out) const {
        cf in[2048], y[2048];
        for (int d = 0; d < 4; d++) {
            const VRBand &             b = s.bands[d];
            const std::vector<float> * w = wave[d < 2 ? 1 : d];
            const int                  n = b.n_fft, start = t * b.hop - n / 2, size = (int) w[0].size();
            for (int i = 0; i < n; i++) {
                const int p = start + i;
                in[i]       = p >= 0 && p < size ? cf(w[0][p] * s.window[d][i], w[1][p] * s.window[d][i]) : cf(0.0f, 0.0f);
            }
            s.fft[d].forward(in, y);
            for (int k = b.from; k < b.to; k++) {
                const cf    p = y[k], q = std::conj(y[(n - k) % n]);
                const int   at = s.offset[d] + k - b.from;
                const float g  = 0.5f * s.pre[at];
                out[at]        = (p + q) * g;
                const cf r     = p - q;
                out[s.bins + at] = cf(r.imag() * g, -r.real() * g);
            }
        }
    }
};
