// logs, roots and powers over whole rows, eight at a time where the cpu can
#pragma once

#include "../hsvc/fast-dot.h"

#include <algorithm>
#include <cmath>

namespace runo::midi {

#ifdef HSVC_AVX2
// cephes logf and expf, good to a float's last bit or two
HSVC_TARGET inline __m256 log8(__m256 x) {
    const __m256i bits = _mm256_castps_si256(x);
    __m256        e    = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_srli_epi32(bits, 23), _mm256_set1_epi32(126)));
    x                  = _mm256_or_ps(_mm256_castsi256_ps(_mm256_and_si256(bits, _mm256_set1_epi32(0x007fffff))), _mm256_set1_ps(0.5f));
    const __m256 low   = _mm256_cmp_ps(x, _mm256_set1_ps(0.707106781186547524f), _CMP_LT_OQ);
    e                  = _mm256_sub_ps(e, _mm256_and_ps(_mm256_set1_ps(1.0f), low));
    x                  = _mm256_sub_ps(_mm256_add_ps(x, _mm256_and_ps(x, low)), _mm256_set1_ps(1.0f));
    const __m256 z     = _mm256_mul_ps(x, x);
    __m256       y     = _mm256_set1_ps(7.0376836292e-2f);
    for (float c : { -1.1514610310e-1f, 1.1676998740e-1f, -1.2420140846e-1f, 1.4249322787e-1f, -1.6668057665e-1f, 2.0000714765e-1f, -2.4999993993e-1f, 3.3333331174e-1f }) y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(c));
    y = _mm256_mul_ps(_mm256_mul_ps(y, x), z);
    y = _mm256_fmadd_ps(e, _mm256_set1_ps(-2.12194440e-4f), y);
    y = _mm256_fnmadd_ps(z, _mm256_set1_ps(0.5f), y);
    return _mm256_fmadd_ps(e, _mm256_set1_ps(0.693359375f), _mm256_add_ps(x, y));
}

HSVC_TARGET inline __m256 exp8(__m256 x) {
    x              = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-87.3f)), _mm256_set1_ps(88.3f));
    const __m256 n = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504088896341f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    x              = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693359375f), x);
    x              = _mm256_fnmadd_ps(n, _mm256_set1_ps(-2.12194440e-4f), x);
    __m256 y       = _mm256_set1_ps(1.9875691500e-4f);
    for (float c : { 1.3981999507e-3f, 8.3334519073e-3f, 4.1665795894e-2f, 1.6666665459e-1f, 5.0000001201e-1f, 1.0f, 1.0f }) y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(c));
    return _mm256_mul_ps(y, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)), 23)));
}

HSVC_TARGET inline int log_row8(const float * x, float add, float * out, int n) {
    int i = 0;
    for (; i + 8 <= n; i += 8) _mm256_storeu_ps(out + i, log8(_mm256_add_ps(_mm256_loadu_ps(x + i), _mm256_set1_ps(add))));
    return i;
}

HSVC_TARGET inline int gain_row8(const float * e, const float * m, float * out, int n) {
    const __m256 eps = _mm256_set1_ps(1e-6f), two = _mm256_set1_ps(2.0f), root = _mm256_set1_ps(1.41421356237309505f), low = _mm256_set1_ps(1e-4f), by = _mm256_set1_ps(-0.98f);
    int          i   = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 g = exp8(_mm256_mul_ps(by, log8(_mm256_add_ps(eps, _mm256_loadu_ps(m + i)))));
        const __m256 v = _mm256_sub_ps(_mm256_sqrt_ps(_mm256_fmadd_ps(_mm256_loadu_ps(e + i), g, two)), root);
        _mm256_storeu_ps(out + i, log8(_mm256_add_ps(v, low)));
    }
    return i;
}
#endif

// out = log(x + add)
inline void log_row(const float * x, float add, float * out, int n) {
    int i = 0;
#ifdef HSVC_AVX2
    if (hsvc::has_fast_dot()) i = log_row8(x, add, out, n);
#endif
    for (; i < n; i++) out[i] = std::log(x[i] + add);
}

// out = log(sqrt(e / (1e-6 + m)^0.98 + 2) - sqrt(2) + 1e-4)
inline void gain_row(const float * e, const float * m, float * out, int n) {
    int i = 0;
#ifdef HSVC_AVX2
    if (hsvc::has_fast_dot()) i = gain_row8(e, m, out, n);
#endif
    for (; i < n; i++) out[i] = std::log(std::sqrt(e[i] / std::pow(1e-6f + m[i], 0.98f) + 2.0f) - 1.41421356237309505f + 1e-4f);
}

}  // namespace runo::midi
