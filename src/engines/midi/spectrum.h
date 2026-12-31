// power on a log frequency axis for the whole recording, windows are cut out of it instead of being worked out again
#pragma once

#include "net.h"
#include "wide.h"

namespace runo::midi {

constexpr int kRate = 16000, kHop = 160, kKeys = 88, kLowest = 21;

// rows of a filterbank without their zeros
class Bank {
  public:
    Bank() = default;
    Bank(std::vector<float> rows, int count) : rows_(std::move(rows)), count_(count), bins_((int) (rows_.size() / count)) {
        for (int i = 0; i < count; i++) {
            const float * r  = rows_.data() + (size_t) i * bins_;
            int           lo = 0, hi = bins_;
            while (lo < hi && r[lo] == 0) lo++;
            while (hi > lo && r[hi - 1] == 0) hi--;
            span_.push_back({ lo, hi });
        }
    }

    int count() const { return count_; }

    int top() const {
        int hi = 0;
        for (const auto & s : span_) hi = std::max(hi, s.second);
        return hi;
    }

    void apply(const float * power, float * out) const {
        for (int i = 0; i < count_; i++) out[i] = hsvc::dot(rows_.data() + (size_t) i * bins_ + span_[i].first, power + span_[i].first, span_[i].second - span_[i].first);
    }

  private:
    std::vector<float>               rows_;
    int                              count_ = 0, bins_ = 0;
    std::vector<std::pair<int, int>> span_;
};

class Spectrum {
  public:
    // bins of the long window come first, they reach past the lanes on both sides so harmonics are only a shift away
    static constexpr int kBins = 288;
    static constexpr float kFloor = 1e-5f;

    explicit Spectrum(const hsvc::Weights & w) : long_(2048), short_(512), long_win_(hsvc::hann(2048)), short_win_(hsvc::hann(512)) {
        ggml_tensor * a = w.get("bank.long"), * b = w.get("bank.short");
        far_            = Bank(values(a), (int) a->ne[1]);
        near_           = Bank(values(b), (int) b->ne[1]);
        shifts_         = w.ints("dt.shifts");
        below_          = w.u32("dt.below");
    }

    int bins() const { return far_.count() + near_.count(); }
    int far_bins() const { return far_.count(); }
    int channels() const { return (int) shifts_.size() + 1; }

    // where the first bin of a channel sits
    int start(int channel) const { return channel < (int) shifts_.size() ? shifts_[channel] : far_.count(); }

    // frames before and after the audio are silence
    void listen(std::vector<float> audio) {
        x_      = std::move(audio);
        frames_ = (int) (x_.size() / kHop) + 1 + 2 * kPad;
        power_.assign((size_t) frames_ * bins(), 0.0f);
        hsvc::parallel_for(frames_, [&](int f0, int f1) {
            Work work;
            for (int f = f0; f < f1; f++) frame((int64_t) (f - kPad) * kHop, 0, (int64_t) x_.size(), 0, power_.data() + (size_t) f * bins(), work);
        }, 64);
    }

    const std::vector<float> & audio() const { return x_; }

    bool silent(int64_t from, int64_t to) const {
        for (int64_t i = std::max<int64_t>(from, 0); i < std::min(to, (int64_t) x_.size()); i++)
            if (std::fabs(x_[i]) > 1e-5f) return false;
        return true;
    }

    // the loudest a key and its first harmonics get between two times, in db
    float level(double from, double to, int key) const {
        static const int harmonics[4] = { 0, 36, 57, 72 };
        const int        a = std::clamp((int) (from * 100) + kPad, 0, frames_ - 1), b = std::clamp((int) (to * 100) + kPad + 1, a + 1, frames_), first = 3 * std::clamp(key, 0, kKeys - 1) + below_;
        float            top = 1e-9f;
        for (int f = a; f < b; f++) {
            const float * p   = power_.data() + (size_t) f * bins();
            float         sum = 0;
            for (int h : harmonics)
                if (first + h < far_.count()) sum += p[first + h];
            top = std::max(top, sum);
        }
        return 10 * std::log10(top);
    }

    // [frames][bins] of the audio from sample `from` on, everything outside of the window counts as silence like it did in training
    void window(int64_t from, int count, std::vector<float> & out) const {
        const int     n = bins();
        const int64_t size = (int64_t) count * kHop;
        out.resize((size_t) count * n);
        const bool on_grid = from % kHop == 0;
        const int64_t base = from / kHop + kPad;
        Work          work;
        for (int f = 0; f < count; f++) {
            float *       o    = out.data() + (size_t) f * n;
            const int64_t mid  = (int64_t) f * kHop, g = base + f;
            const bool    far = mid >= 1024 && mid + 1024 <= size, near = mid >= 256 && mid + 256 <= size;
            const bool    known = on_grid && g >= 0 && g < frames_;
            if (on_grid && !known) {
                std::fill_n(o, n, 0.0f);
                continue;
            }
            if (known) std::copy_n(power_.data() + (size_t) g * n, n, o);
            if (!known || !far || !near) frame(from + mid, from, from + size, known && near ? 1 : 0, o, work);
        }
    }

  private:
    static constexpr int kPad = 8;

    struct Work {
        std::vector<float> in, tmp, power;
    };

    // only 1 leaves the short window alone
    void frame(int64_t mid, int64_t lo, int64_t hi, int only, float * out, Work & w) const {
        half(long_, long_win_, far_, mid, lo, hi, out, w);
        if (!only) half(short_, short_win_, near_, mid, lo, hi, out + far_.count(), w);
    }

    void half(const hsvc::PowerFft & fft, const std::vector<float> & win, const Bank & bank, int64_t mid, int64_t lo, int64_t hi, float * out, Work & w) const {
        const int     n = fft.n;
        const int64_t from = mid - n / 2;
        lo = std::max<int64_t>(lo, 0);
        hi = std::min(hi, (int64_t) x_.size());
        w.in.assign(n, 0.0f);
        w.power.resize(n / 2 + 1);
        for (int64_t i = std::max<int64_t>(0, lo - from), end = std::min<int64_t>(n, hi - from); i < end; i++) w.in[i] = x_[from + i] * win[i];
        fft.run(w.in.data(), w.tmp, w.power.data());
        bank.apply(w.power.data(), out);
    }

    hsvc::PowerFft     long_, short_;
    std::vector<float> long_win_, short_win_;
    Bank               far_, near_;
    std::vector<int>   shifts_;
    std::vector<float> x_, power_;
    int                frames_ = 0, below_ = 0;
};

}  // namespace runo::midi
