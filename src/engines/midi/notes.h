// peaks of the maps become notes, two voices can hold the same key
#pragma once

#include "listen.h"

namespace runo::midi {

struct Note {
    double start = 0, end = 0;
    int    pitch = 0;
    float  sure  = 0;
    int    voice = 0;
};

struct Hit {
    double on = 0, off = 0;
    int    pitch = 0, vel = 0;
};

struct Track {
    std::string      name;
    int              program = 0;
    bool             drum    = false;
    std::vector<Hit> notes;
};

struct Limits {
    float on, off, held, second;
    int   low_frames, apart;

    explicit Limits(const hsvc::Weights & w) :
        on(w.f32("dt.t.on_th")), off(w.f32("dt.t.off_th")), held(w.f32("dt.t.fr_th")), second(w.f32("dt.t.v2_th")), low_frames((int) w.f32("dt.t.fr_low_frames")), apart((int) w.f32("dt.t.on_nms")) {}
};

inline int nearest(double v) { return (int) std::nearbyint(v); }

inline void read_voice(const Impression & m, int voice, const Limits & lim, std::vector<Note> & out) {
    const int   T = m.frames;
    const float need = voice ? lim.second : lim.on;
    const float *on = m.maps[voice * 3].data(), *held = m.maps[voice * 3 + 1].data(), *off = m.maps[voice * 3 + 2].data();
    for (int l = 0; l < kKeys; l++) {
        auto at   = [&](const float * p, int t) { return p[(size_t) t * kKeys + l]; };
        auto peak = [&](const float * p, int t, float th) {
            const float v = at(p, t);
            return v >= th && (t == 0 || v > at(p, t - 1)) && (t + 1 >= T || v >= at(p, t + 1));
        };
        auto between = [&](const float * p, int t) {
            const float v = at(p, t), a = t > 0 ? at(p, t - 1) : v, b = t + 1 < T ? at(p, t + 1) : v, den = 2 * (v - std::min(a, b));
            return den <= 1e-6f ? 0.0 : std::clamp((double) ((b - a) / den), -0.5, 0.5);
        };
        auto low = [&](int t) {
            for (int k = 0; k < lim.low_frames; k++)
                if (t + k < T && at(held, t + k) >= lim.held) return false;
            return true;
        };
        std::vector<int> ons;
        for (int t = 0; t < T; t++)
            if (peak(on, t, need)) ons.push_back(t);
        if (ons.empty()) continue;
        std::vector<int> order(ons.size());
        for (size_t i = 0; i < ons.size(); i++) order[i] = (int) i;
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return at(on, ons[a]) > at(on, ons[b]); });
        std::vector<bool> keep(ons.size(), true);
        for (int i : order) {
            if (!keep[i]) continue;
            for (int j = i - 1; j >= 0 && ons[i] - ons[j] <= lim.apart; j--) keep[j] = false;
            for (int j = i + 1; j < (int) ons.size() && ons[j] - ons[i] <= lim.apart; j++) keep[j] = false;
        }
        std::vector<int> kept;
        for (size_t i = 0; i < ons.size(); i++)
            if (keep[i]) kept.push_back(ons[i]);
        for (size_t i = 0; i < kept.size(); i++) {
            const int t0 = kept[i], next = i + 1 < kept.size() ? kept[i + 1] : T;
            int       gone = T, let_go = T;
            for (int t = t0 + 1; t < T && t <= next; t++)
                if (low(t)) {
                    gone = t;
                    break;
                }
            for (int t = t0 + 2; t < T && t <= std::min(gone, next); t++)
                if (peak(off, t, lim.off)) {
                    let_go = t;
                    break;
                }
            const double u0 = t0 + between(on, t0);
            double       u1;
            if (let_go < T) u1 = let_go + between(off, let_go);
            else if (gone <= next) u1 = gone - 0.5;
            else u1 = next + (next < T ? between(on, next) : 0.0);
            const double start = u0 * kFrame;
            out.push_back({ start, std::max(u1 * kFrame, start + 0.02), kLowest + l, 0, voice });
        }
    }
}

inline std::vector<Note> read_notes(const Impression & m, const Limits & lim) {
    std::vector<Note> out;
    for (int v = 0; v < 2; v++) read_voice(m, v, lim, out);
    for (Note & n : out) n.sure = m.at(n.voice ? kOnset2 : kOnset, std::clamp(nearest(n.start / kFrame), 0, m.frames - 1), n.pitch - kLowest);
    std::stable_sort(out.begin(), out.end(), [](const Note & a, const Note & b) { return a.start != b.start ? a.start < b.start : a.end != b.end ? a.end < b.end : a.pitch < b.pitch; });
    return out;
}

}  // namespace runo::midi
