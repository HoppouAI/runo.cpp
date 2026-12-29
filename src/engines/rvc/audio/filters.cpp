#include "audio/filters.h"

#include "../../hsvc/dsp.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <stdexcept>

namespace rvc {
namespace {

using cplx = std::complex<double>;

std::vector<double> poly_from_roots(const std::vector<cplx> & roots) {
    std::vector<cplx> p{1.0};
    for (const auto & r : roots) {
        std::vector<cplx> next(p.size() + 1, 0.0);
        for (size_t i = 0; i < p.size(); ++i) {
            next[i] += p[i];
            next[i + 1] -= p[i] * r;
        }
        p = std::move(next);
    }
    std::vector<double> out(p.size());
    for (size_t i = 0; i < p.size(); ++i) out[i] = p[i].real();
    return out;
}

std::vector<double> lfilter(const IirFilter & f, const std::vector<double> & x, std::vector<double> z) {
    size_t n = f.a.size();
    std::vector<double> y(x.size());
    double a0 = f.a[0];
    for (size_t i = 0; i < x.size(); ++i) {
        double xi = x[i];
        double yi = (f.b[0] * xi + z[0]) / a0;
        for (size_t k = 1; k < n; ++k) {
            double next = k < n - 1 ? z[k] : 0.0;
            z[k - 1] = f.b[k] / a0 * xi + next - f.a[k] / a0 * yi;
        }
        y[i] = yi;
    }
    return y;
}

}

IirFilter butter_highpass(int order, double cutoff_hz, double sample_rate) {
    double fs = 2.0;
    double warped = 2.0 * fs * std::tan(hsvc::kPi * (cutoff_hz / (sample_rate / 2.0)) / fs);
    std::vector<cplx> poles;
    for (int k = -order + 1; k < order; k += 2) {
        poles.push_back(-std::exp(cplx(0, hsvc::kPi * k / (2.0 * order))));
    }
    std::vector<cplx> zeros(order, 0.0);
    std::vector<cplx> hp_poles;
    cplx prod_p = 1.0;
    for (auto & p : poles) {
        hp_poles.push_back(warped / p);
        prod_p *= -p;
    }
    double gain = (1.0 / prod_p).real();
    cplx zprod = 1.0, pprod = 1.0;
    std::vector<cplx> zd, pd;
    for (auto & z : zeros) {
        zd.push_back((2.0 * fs + z) / (2.0 * fs - z));
        zprod *= 2.0 * fs - z;
    }
    for (auto & p : hp_poles) {
        pd.push_back((2.0 * fs + p) / (2.0 * fs - p));
        pprod *= 2.0 * fs - p;
    }
    gain *= (zprod / pprod).real();
    IirFilter f;
    f.b = poly_from_roots(zd);
    for (auto & v : f.b) v *= gain;
    f.a = poly_from_roots(pd);
    return f;
}

std::vector<double> lfilter_zi(const IirFilter & f) {
    size_t n = f.a.size() - 1;
    std::vector<std::vector<double>> m(n, std::vector<double>(n + 1, 0.0));
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < n; ++j) {
            double comp = 0;
            if (i == 0) comp = -f.a[j + 1] / f.a[0];
            else if (j == i - 1) comp = 1.0;
            m[j][i] = (i == j ? 1.0 : 0.0) - comp;
        }
    }
    for (size_t i = 0; i < n; ++i) m[i][n] = f.b[i + 1] - f.a[i + 1] * f.b[0];
    for (size_t c = 0; c < n; ++c) {
        size_t piv = c;
        for (size_t r = c + 1; r < n; ++r) {
            if (std::abs(m[r][c]) > std::abs(m[piv][c])) piv = r;
        }
        std::swap(m[c], m[piv]);
        for (size_t r = 0; r < n; ++r) {
            if (r == c) continue;
            double factor = m[r][c] / m[c][c];
            for (size_t k = c; k <= n; ++k) m[r][k] -= factor * m[c][k];
        }
    }
    std::vector<double> zi(n);
    for (size_t i = 0; i < n; ++i) zi[i] = m[i][n] / m[i][i];
    return zi;
}

std::vector<double> filtfilt(const IirFilter & f, const std::vector<double> & x) {
    size_t padlen = 3 * std::max(f.a.size(), f.b.size());
    if (x.size() <= padlen) throw std::runtime_error("audio too short to filter");
    std::vector<double> ext;
    ext.reserve(x.size() + 2 * padlen);
    for (size_t i = padlen; i >= 1; --i) ext.push_back(2 * x[0] - x[i]);
    ext.insert(ext.end(), x.begin(), x.end());
    size_t last = x.size() - 1;
    for (size_t i = 1; i <= padlen; ++i) ext.push_back(2 * x[last] - x[last - i]);
    auto zi = lfilter_zi(f);
    auto scaled = [&](double v) {
        auto z = zi;
        for (auto & e : z) e *= v;
        return z;
    };
    auto y = lfilter(f, ext, scaled(ext.front()));
    std::reverse(y.begin(), y.end());
    y = lfilter(f, y, scaled(y.front()));
    std::reverse(y.begin(), y.end());
    return {y.begin() + padlen, y.end() - padlen};
}

std::vector<float> highpass_48hz(const std::vector<float> & x, int sample_rate) {
    static thread_local int cached_rate = 0;
    static thread_local IirFilter filter;
    if (cached_rate != sample_rate) {
        filter = butter_highpass(5, 48.0, sample_rate);
        cached_rate = sample_rate;
    }
    std::vector<double> xd(x.begin(), x.end());
    auto y = filtfilt(filter, xd);
    return {y.begin(), y.end()};
}

std::vector<float> pad_reflect(const std::vector<float> & x, size_t left, size_t right) {
    if (x.empty()) throw std::runtime_error("cannot pad empty audio");
    const int64_t n = static_cast<int64_t>(x.size()), period = 2 * (n - 1);
    std::vector<float> out(x.size() + left + right);
    for (int64_t i = 0; i < static_cast<int64_t>(out.size()); ++i) {
        int64_t m = i - static_cast<int64_t>(left);
        if (m < 0 || m >= n) {
            m = period ? ((m % period) + period) % period : 0;
            if (m >= n) m = period - m;
        }
        out[i] = x[m];
    }
    return out;
}

}
