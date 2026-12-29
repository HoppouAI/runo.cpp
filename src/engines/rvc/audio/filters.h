#pragma once

#include <cstddef>
#include <vector>

namespace rvc {

struct IirFilter {
    std::vector<double> b;
    std::vector<double> a;
};

IirFilter butter_highpass(int order, double cutoff_hz, double sample_rate);
std::vector<double> lfilter_zi(const IirFilter & f);
std::vector<double> filtfilt(const IirFilter & f, const std::vector<double> & x);
std::vector<float> highpass_48hz(const std::vector<float> & x, int sample_rate);

std::vector<float> pad_reflect(const std::vector<float> & x, size_t left, size_t right);

}
