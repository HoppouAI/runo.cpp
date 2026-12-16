#pragma once

#include "sheetsage/model.h"

#include <vector>

namespace yue2::sheetsage {

// Log mel features matching the MERT frontend: centered reflect padded STFT, power spectrum,
// HTK mel filterbank, dB, then per bin normalization. Output is [frames * n_mels], frame major.
std::vector<float> mel_features(const Model & model, const std::vector<float> & waveform, int * n_frames);

}  // namespace yue2::sheetsage
