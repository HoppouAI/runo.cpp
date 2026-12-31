#pragma once

// winograd transforms, 4 outputs of 3 taps at 0 1 -1 1/2 -2 inf and 3 outputs of 2 taps at 0 1 -1 inf
#include <cuda_fp16.h>

template <int R> struct sb_axis;

template <> struct sb_axis<3> {
    static constexpr int M = 4, N = 6;

    static __device__ __forceinline__ void data(const float * d, float * o) {
        o[0] = 0.3086067f*d[0] - 0.46291005f*d[1] - 0.6172134f*d[2] + 0.46291005f*d[3] + 0.3086067f*d[4];
        o[1] = -0.34299717f*d[1] + 0.171498585f*d[2] + 0.857492926f*d[3] + 0.34299717f*d[4];
        o[2] = -0.34299717f*d[1] + 0.857492926f*d[2] - 0.171498585f*d[3] - 0.34299717f*d[4];
        o[3] = 0.632455532f*d[1] + 0.316227766f*d[2] - 0.632455532f*d[3] - 0.316227766f*d[4];
        o[4] = 0.316227766f*d[1] - 0.632455532f*d[2] - 0.316227766f*d[3] + 0.632455532f*d[4];
        o[5] = 0.3086067f*d[1] - 0.46291005f*d[2] - 0.6172134f*d[3] + 0.46291005f*d[4] + 0.3086067f*d[5];
    }

    static __device__ __forceinline__ void taps(const float * d, float * o) {
        o[0] = d[0];
        o[1] = 0.577350269f*d[0] + 0.577350269f*d[1] + 0.577350269f*d[2];
        o[2] = 0.577350269f*d[0] - 0.577350269f*d[1] + 0.577350269f*d[2];
        o[3] = 0.872871561f*d[0] + 0.43643578f*d[1] + 0.21821789f*d[2];
        o[4] = 0.21821789f*d[0] - 0.43643578f*d[1] + 0.872871561f*d[2];
        o[5] = d[2];
    }

    static __device__ __forceinline__ void back(const float * d, float * o) {
        o[0] = 3.24037035f*d[0] + 1.68325082f*d[1] + 1.68325082f*d[2] + 3.86436713f*d[3] + 0.483045892f*d[4];
        o[1] = 1.68325082f*d[1] - 1.68325082f*d[2] + 1.93218357f*d[3] - 0.966091783f*d[4];
        o[2] = 1.68325082f*d[1] + 1.68325082f*d[2] + 0.966091783f*d[3] + 1.93218357f*d[4];
        o[3] = 1.68325082f*d[1] - 1.68325082f*d[2] + 0.483045892f*d[3] - 3.86436713f*d[4] + 3.24037035f*d[5];
    }
};

template <> struct sb_axis<2> {
    static constexpr int M = 3, N = 4;

    static __device__ __forceinline__ void data(const float * d, float * o) {
        o[0] = 0.707106781f*d[0] - 0.707106781f*d[2];
        o[1] = 0.707106781f*d[1] + 0.707106781f*d[2];
        o[2] = -0.707106781f*d[1] + 0.707106781f*d[2];
        o[3] = -0.707106781f*d[1] + 0.707106781f*d[3];
    }

    static __device__ __forceinline__ void taps(const float * d, float * o) {
        o[0] = d[0];
        o[1] = 0.707106781f*d[0] + 0.707106781f*d[1];
        o[2] = 0.707106781f*d[0] - 0.707106781f*d[1];
        o[3] = d[1];
    }

    static __device__ __forceinline__ void back(const float * d, float * o) {
        o[0] = 1.41421356f*d[0] + d[1] + d[2];
        o[1] = d[1] - d[2];
        o[2] = d[1] + d[2] + 1.41421356f*d[3];
    }
};
