#pragma once
// separate-live.h: hands out stems while the rest of the song is still being split

#include "audio-io.h"
#include "audio-resample.h"
#include "separate-ready.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

// what listeners read, 16 bit stereo at 48k per output
struct SepLive {
    void open(size_t outputs, int length) {
        std::lock_guard<std::mutex> lock(mtx);
        pcm.assign(outputs, {});
        for (auto & p : pcm) {
            p.reserve((size_t) 2 * length);
        }
    }

    void close() {
        std::lock_guard<std::mutex> lock(mtx);
        std::vector<std::vector<int16_t>>().swap(pcm);
    }

    void add(size_t output, const std::vector<int16_t> & x) {
        std::lock_guard<std::mutex> lock(mtx);
        pcm[output].insert(pcm[output].end(), x.begin(), x.end());
    }

    std::vector<size_t> frames() {
        std::lock_guard<std::mutex> lock(mtx);
        std::vector<size_t>         out;
        for (const auto & p : pcm) {
            out.push_back(p.size() / 2);
        }
        return out;
    }

    std::string read(size_t output, size_t from) {
        std::lock_guard<std::mutex> lock(mtx);
        if (output >= pcm.size() || from >= pcm[output].size() / 2) {
            return "";
        }
        const auto & p = pcm[output];
        return std::string((const char *) (p.data() + 2 * from), (p.size() - 2 * from) * sizeof(int16_t));
    }

  private:
    std::mutex                        mtx;
    std::vector<std::vector<int16_t>> pcm;
};

struct SepTrack {
    std::vector<float> x;          // planar 48k
    int                ready = 0;  // 48k samples
    int                taken = 0;  // samples at the model rate
};

static int sep_gcd(int a, int b) {
    return b ? sep_gcd(b, a % b) : a;
}

// seams land where both rates share a whole sample, so this matches resampling the song in one go
static void sep_extend(SepTrack & t, int L, int n, int sr, int ready, const std::function<void(int, int, float *)> & read) {
    const int g = sep_gcd(sr, 48000), in = sr / g, up = 48000 / g, margin = (RESAMPLE_N_TAPS / in + 1) * in;
    const int to = ready >= n ? n : (std::max)(0, ready - margin) / in * in;
    if (to <= t.taken) {
        return;
    }
    if (t.x.empty()) {
        t.x.assign((size_t) 2 * L, 0.0f);
    }
    const int          a = (std::max)(0, t.taken - margin), b = (std::min)(n, to + margin);
    std::vector<float> part((size_t) 2 * (b - a));
    read(a, b - a, part.data());
    int       n2   = 0;
    float *   rs   = audio_resample(part.data(), b - a, sr, 48000, 2, &n2);
    const int at   = (int) ((int64_t) t.taken / in * up), skip = (t.taken - a) / in * up;
    const int end  = to == n ? L : (std::min)(L, (int) ((int64_t) to / in * up));
    const int have = rs ? (std::max)(0, (std::min)(end - at, n2 - skip)) : 0;
    for (int ch = 0; ch < 2 && have > 0; ch++) {
        memcpy(t.x.data() + (size_t) ch * L + at, rs + (size_t) ch * n2 + skip, (size_t) have * sizeof(float));
    }
    free(rs);
    t.taken = to;
    t.ready = end;
}

struct SepView {
    const float * x     = nullptr;
    int           ready = 0;
};

// adds whatever every part of an output already covers
static void sep_emit(SepLive & live, size_t output, int & done, int L, const std::vector<SepView> & terms) {
    int to = L;
    for (const auto & v : terms) {
        to = (std::min)(to, v.ready);
    }
    if (to <= done) {
        return;
    }
    std::vector<int16_t> pcm((size_t) 2 * (to - done));
    for (int ch = 0; ch < 2; ch++) {
        for (int i = done; i < to; i++) {
            const size_t k = (size_t) ch * L + i;
            float        v = terms[0].x[k];
            for (size_t t = 1; t < terms.size(); t++) {
                v -= terms[t].x[k];
            }
            pcm[(size_t) 2 * (i - done) + ch] = (int16_t) (wav_clamp1(wav_sanitize(v)) * 32767.0f);
        }
    }
    live.add(output, pcm);
    done = to;
}
