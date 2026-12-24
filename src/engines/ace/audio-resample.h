#pragma once
// audio-resample.h: polyphase sample rate conversion via pre-computed
// Kaiser-windowed sinc filter. No external dependencies.
// Part of acestep.cpp. MIT license.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#ifndef M_PI
#    define M_PI 3.14159265358979323846
#endif

// Polyphase resampler with pre-computed Kaiser-windowed sinc filter.
//
// Instead of computing bessel_i0 + sqrt + sin per output sample (O(N_out * N_taps)),
// we build a polyphase table once: table[phase][tap] = sinc(d) * kaiser(d).
// The hot loop is then just a table lookup + dot product -- no transcendentals.
//
// Table size: 256 phases * 64 taps * 4 bytes = 64 KB (fits L1 cache).

#define RESAMPLE_N_TAPS   64
#define RESAMPLE_N_PHASES 256
#define RESAMPLE_HALF_LEN (RESAMPLE_N_TAPS / 2)

// Bessel I0 via Taylor series. Only used during table construction
// (called RESAMPLE_N_PHASES * RESAMPLE_N_TAPS = 16384 times total, not millions).
static double audio_resample_bessel_i0(double x) {
    double sum  = 1.0;
    double term = 1.0;
    double y    = x * x * 0.25;
    for (int k = 1; k < 30; k++) {
        term *= y / ((double) k * (double) k);
        sum += term;
        if (term < sum * 1e-15) {
            break;
        }
    }
    return sum;
}

// Build polyphase filter bank.
//
// For output sample i at position center = i / ratio in input space:
//   center_int = floor(center), frac = center - center_int
//   phase = frac * N_PHASES
//   base  = center_int - HALF_LEN + 1
//   for tap 0..N_TAPS-1: h = table[phase][tap], input = src[base + tap]
//
// d (distance from center to tap) = frac + HALF_LEN - 1 - tap
// This depends only on phase and tap, so we can pre-compute everything.
static void audio_resample_build_table(float table[][RESAMPLE_N_TAPS], double fc, double beta) {
    double inv_i0b = 1.0 / audio_resample_bessel_i0(beta);

    for (int p = 0; p <= RESAMPLE_N_PHASES; p++) {
        double frac = (double) p / (double) RESAMPLE_N_PHASES;

        for (int tap = 0; tap < RESAMPLE_N_TAPS; tap++) {
            double d = frac + (double) (RESAMPLE_HALF_LEN - 1 - tap);

            // windowed sinc
            double sinc_val;
            if (fabs(d) < 1e-9) {
                sinc_val = 2.0 * fc;
            } else {
                sinc_val = sin(2.0 * M_PI * fc * d) / (M_PI * d);
            }

            // Kaiser window
            double t = d / (double) RESAMPLE_HALF_LEN;
            double win;
            if (t < -1.0 || t > 1.0) {
                win = 0.0;
            } else {
                win = audio_resample_bessel_i0(beta * sqrt(1.0 - t * t)) * inv_i0b;
            }

            table[p][tap] = (float) (sinc_val * win);
        }
    }
}

// Resample a planar float audio buffer from sr_in to sr_out.
//
// in:     planar float [ch0: n_in samples][ch1: n_in samples][...]
// n_in:   samples per channel in the input
// sr_in:  input sample rate (e.g. 44100)
// sr_out: output sample rate (e.g. 48000)
// nch:    number of channels (1 or 2)
// n_out:  receives the output sample count per channel
//
// Returns a malloc'd planar buffer [ch0: n_out][ch1: n_out][...].
// Caller must free() the result.
// Returns NULL on error (bad sr, alloc failure).
static float * audio_resample(const float * in, int n_in, int sr_in, int sr_out, int nch, int * n_out) {
    if (!in || n_in <= 0 || sr_in <= 0 || sr_out <= 0 || nch <= 0) {
        *n_out = 0;
        return NULL;
    }

    // passthrough: no conversion needed
    if (sr_in == sr_out) {
        size_t  sz  = (size_t) n_in * (size_t) nch * sizeof(float);
        float * out = (float *) malloc(sz);
        if (!out) {
            fprintf(stderr, "[Audio-Resample] OOM passthrough buffer (%zu bytes)\n", sz);
            *n_out = 0;
            return NULL;
        }
        *n_out = n_in;
        memcpy(out, in, sz);
        return out;
    }

    double ratio = (double) sr_out / (double) sr_in;
    *n_out       = (int) ((double) n_in * ratio);
    if (*n_out <= 0) {
        *n_out = 0;
        return NULL;
    }

    float * out = (float *) malloc((size_t) (*n_out) * (size_t) nch * sizeof(float));
    if (!out) {
        *n_out = 0;
        return NULL;
    }

    // Kaiser window parameter (beta=9.0 gives ~80 dB stopband)
    double beta = 9.0;

    // cutoff: lowpass at the lower of the two rates to prevent aliasing
    double fc = 0.5 * ((ratio < 1.0) ? ratio : 1.0);

    // build polyphase filter table (one-time cost: ~16K coeff, microseconds)
    float(*table)[RESAMPLE_N_TAPS] =
        (float(*)[RESAMPLE_N_TAPS]) malloc((RESAMPLE_N_PHASES + 1) * RESAMPLE_N_TAPS * sizeof(float));
    if (!table) {
        free(out);
        *n_out = 0;
        return NULL;
    }
    audio_resample_build_table(table, fc, beta);

    const int total = *n_out;
    auto      run   = [=](int i0, int i1) {
        for (int i = i0; i < i1; i++) {
            // whole number position, a float one loses the fraction a minute or two into a song
            int64_t pos      = (int64_t) i * sr_in;
            int     center_i = (int) (pos / sr_out);
            float   phase_f  = (float) ((double) (pos % sr_out) * RESAMPLE_N_PHASES / sr_out);
            int     phase    = (std::min)((int) phase_f, RESAMPLE_N_PHASES - 1);
            float   mix      = phase_f - (float) phase;
            int     base     = center_i - RESAMPLE_HALF_LEN + 1;
            bool    inside   = base >= 0 && base + RESAMPLE_N_TAPS <= n_in;

            const float * h0 = table[phase];
            const float * h1 = table[phase + 1];
            float         h[RESAMPLE_N_TAPS];
            float         wgt = 0.0f;
            for (int tap = 0; tap < RESAMPLE_N_TAPS; tap++) {
                h[tap] = h0[tap] + mix * (h1[tap] - h0[tap]);
            }
            for (int tap = 0; tap < RESAMPLE_N_TAPS; tap++) {
                wgt += h[tap];
            }
            for (int ch = 0; ch < nch; ch++) {
                const float * src = in + (size_t) ch * n_in;
                float         edge[RESAMPLE_N_TAPS];
                const float * x = inside ? src + base : edge;
                for (int tap = 0; !inside && tap < RESAMPLE_N_TAPS; tap++) {
                    edge[tap] = src[(std::min)((std::max)(base + tap, 0), n_in - 1)];
                }
                float acc[8] = { 0 };
                for (int tap = 0; tap < RESAMPLE_N_TAPS; tap += 8) {
                    for (int k = 0; k < 8; k++) {
                        acc[k] += x[tap + k] * h[tap + k];
                    }
                }
                float sum = (acc[0] + acc[1]) + (acc[2] + acc[3]) + (acc[4] + acc[5]) + (acc[6] + acc[7]);
                out[(size_t) ch * total + i] = wgt > 1e-12f ? sum / wgt : 0.0f;
            }
        }
    };

    int nt = (std::max)(1, (std::min)((int) std::thread::hardware_concurrency() / 2, 16));
    nt     = (std::min)(nt, total / 65536 + 1);
    std::vector<std::thread> workers;
    for (int t = 1; t < nt; t++) {
        workers.emplace_back(run, (int) ((int64_t) total * t / nt), (int) ((int64_t) total * (t + 1) / nt));
    }
    run(0, (int) ((int64_t) total / nt));
    for (auto & w : workers) {
        w.join();
    }

    free(table);
    return out;
}
