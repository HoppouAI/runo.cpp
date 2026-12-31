// many dot products against one vector, with avx2 where the cpu has it
#pragma once

#include "ggml-cpu.h"

#include <cstddef>

#if defined(__x86_64__) || defined(_M_X64)
#    include <immintrin.h>
#    define HSVC_AVX2 1
#    if defined(_MSC_VER) && !defined(__clang__)
#        define HSVC_TARGET
#    else
#        define HSVC_TARGET __attribute__((target("avx2,fma")))
#    endif
#endif

namespace hsvc {

// lanes added side by side, a plain sum would not get vectorized
inline float dot_lanes(const float * a, const float * b, int n) {
    float lane[16] = {}, sum = 0;
    int   i        = 0;
    for (; i + 16 <= n; i += 16)
        for (int k = 0; k < 16; k++) lane[k] += a[i + k] * b[i + k];
    for (; i < n; i++) sum += a[i] * b[i];
    for (float v : lane) sum += v;
    return sum;
}

#ifdef HSVC_AVX2
HSVC_TARGET inline void dots_avx2(const float * rows, const float * x, int count, int n, float * out) {
    for (int r = 0; r < count; r += 4) {
        const float * p[4] = { rows + (size_t) r * n, rows + (size_t) (r + 1) * n, rows + (size_t) (r + 2) * n, rows + (size_t) (r + 3) * n };
        __m256        a[4], b[4];
        for (int j = 0; j < 4; j++) a[j] = b[j] = _mm256_setzero_ps();
        for (int i = 0; i < n; i += 16) {
            const __m256 lo = _mm256_loadu_ps(x + i), hi = _mm256_loadu_ps(x + i + 8);
            a[0] = _mm256_fmadd_ps(_mm256_loadu_ps(p[0] + i), lo, a[0]);
            b[0] = _mm256_fmadd_ps(_mm256_loadu_ps(p[0] + i + 8), hi, b[0]);
            a[1] = _mm256_fmadd_ps(_mm256_loadu_ps(p[1] + i), lo, a[1]);
            b[1] = _mm256_fmadd_ps(_mm256_loadu_ps(p[1] + i + 8), hi, b[1]);
            a[2] = _mm256_fmadd_ps(_mm256_loadu_ps(p[2] + i), lo, a[2]);
            b[2] = _mm256_fmadd_ps(_mm256_loadu_ps(p[2] + i + 8), hi, b[2]);
            a[3] = _mm256_fmadd_ps(_mm256_loadu_ps(p[3] + i), lo, a[3]);
            b[3] = _mm256_fmadd_ps(_mm256_loadu_ps(p[3] + i + 8), hi, b[3]);
        }
        const __m256 s = _mm256_hadd_ps(_mm256_hadd_ps(_mm256_add_ps(a[0], b[0]), _mm256_add_ps(a[1], b[1])), _mm256_hadd_ps(_mm256_add_ps(a[2], b[2]), _mm256_add_ps(a[3], b[3])));
        _mm_storeu_ps(out + r, _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1)));
    }
}

HSVC_TARGET inline float dot_avx2(const float * a, const float * b, int n) {
    __m256 s[4];
    for (int j = 0; j < 4; j++) s[j] = _mm256_setzero_ps();
    int i = 0;
    for (; i + 32 <= n; i += 32) {
        s[0] = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s[0]);
        s[1] = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s[1]);
        s[2] = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16), s[2]);
        s[3] = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24), s[3]);
    }
    for (; i + 8 <= n; i += 8) s[0] = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s[0]);
    const __m256 all = _mm256_add_ps(_mm256_add_ps(s[0], s[1]), _mm256_add_ps(s[2], s[3]));
    const __m128 two = _mm_add_ps(_mm256_castps256_ps128(all), _mm256_extractf128_ps(all, 1));
    const __m128 one = _mm_add_ps(two, _mm_movehl_ps(two, two));
    float        sum = _mm_cvtss_f32(_mm_add_ss(one, _mm_shuffle_ps(one, one, 1)));
    for (; i < n; i++) sum += a[i] * b[i];
    return sum;
}
#endif

// ggml built with it means the program needs such a cpu anyway
inline bool has_fast_dot() {
    static const bool fast = ggml_cpu_has_avx2() && ggml_cpu_has_fma();
    return fast;
}

inline float dot(const float * a, const float * b, int n) {
#ifdef HSVC_AVX2
    if (has_fast_dot()) return dot_avx2(a, b, n);
#endif
    return dot_lanes(a, b, n);
}

// rows is [count][n], count has to divide by 4 and n by 16
inline void dots(const float * rows, const float * x, int count, int n, float * out) {
#ifdef HSVC_AVX2
    if (has_fast_dot()) return dots_avx2(rows, x, count, n, out);
#endif
    for (int r = 0; r < count; r++) out[r] = dot_lanes(rows + (size_t) r * n, x, n);
}

}  // namespace hsvc
