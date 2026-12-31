#pragma once

#include "ggml.h"

// the lowest a gelu goes, the zero point of its 8 bit values
#define GGML_AXIAL_ZERO 0.17f

#ifdef __cplusplus
extern "C" {
#endif

// byte offsets into what ggml_axial_pack writes
struct ggml_axial_layout {
    size_t an, gate_w, gate_b, gain, qkv, out, fn, up, up_s, up_b, down, down_s, down_b, norm, size;
};

GGML_API struct ggml_axial_layout ggml_axial_layout_of(int64_t dim, int64_t heads);

#ifdef __cplusplus
}
#endif
