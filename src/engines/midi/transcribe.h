// audio to midi with the dettato models: one instrument, a whole mix sorted into instruments, or drums
#pragma once

#include "drums.h"
#include "group.h"
#include "repair.h"
#include "tune.h"

namespace runo::midi {

enum class Mode { Notes, Mix, Drums };

struct Transcription {
    std::vector<Track> tracks;
    double             cents = 0;
    size_t             heard = 0;
};

class Transcriber {
  public:
    Transcriber(const std::string & file, const std::string & device) : dev_(device), w_(file, "runo-dettato", &dev_), limits_(w_), sound_(w_), repairer_(w_, dev_), grouper_(w_, dev_), drummer_(w_, dev_) {}

    size_t       bytes() const { return w_.bytes() + (listener_ ? listener_->bytes() : 0); }
    const char * device() const { return ggml_backend_name(dev_.gpu); }

    // what a run would like to have on the card, and the least it can do with
    static size_t wants(Mode mode, double seconds) { return mode == Mode::Drums ? (size_t) 1200 << 20 : kBatch * kWindowBytes + kSpare + kept(mode, seconds); }

    // mono audio, step gets called with 0 to 1 and can throw to stop
    Transcription run(const std::vector<float> & audio, int rate, Mode mode, const Step & step) {
        Transcription out;
        if (mode != Mode::Drums) pitched(out, audio, rate, mode, part(step, 0.0, mode == Mode::Mix ? 0.88 : 1.0));
        // the drum model listens for cymbals above 7.8 kHz, there are none in audio from a lower rate
        if (mode == Mode::Drums || (mode == Mode::Mix && rate >= 40000)) {
            Track t;
            t.name  = "drums";
            t.drum  = true;
            t.notes = drummer_.run(hsvc::resample(audio, rate, Drummer::kRate44), part(step, mode == Mode::Mix ? 0.88 : 0.0, 1.0));
            if (!t.notes.empty()) out.tracks.push_back(std::move(t));
        }
        return out;
    }

  private:
    static constexpr int    kBatch       = 8;
    static constexpr size_t kWindowBytes = (size_t) 470 << 20, kSpare = (size_t) 500 << 20;

    // the insides of the listener for every frame and key, a mix needs three of them
    static size_t kept(Mode mode, double seconds) { return (size_t) (seconds / kFrame) * kKeys * kChannels * sizeof(ggml_fp16_t) * (mode == Mode::Mix ? 3 : 1); }

    static Step part(const Step & step, double from, double to) {
        if (!step) return nullptr;
        return [=](double at) { step(from + (to - from) * at); };
    }

    void pitched(Transcription & out, const std::vector<float> & audio, int rate, Mode mode, const Step & step) {
        std::vector<float> x      = hsvc::resample(audio, rate, kRate);
        const Tuning       tuning = find_tuning(x, kRate);
        double             faster = 1;
        out.cents                 = tuning.cents;
        if (std::fabs(tuning.cents) >= 10 && tuning.sure >= 0.12) {
            const int to = (int) std::lround(kTurn * std::exp2(tuning.cents / 1200));
            if (to != kTurn) {
                x      = hsvc::resample(x, kTurn, to);
                faster = (double) kTurn / to;
            }
        }
        if (x.empty()) return;
        const double seconds = (double) x.size() / kRate;
        sound_.listen(std::move(x));

        size_t             free = 0, total = 0;
        ggml_backend_dev_t dev  = ggml_backend_get_device(dev_.gpu);
        ggml_backend_dev_memory(dev, &free, &total);
        const bool card  = ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU;
        int        batch = kBatch;
        if (listener_) free += listener_->bytes();
        while (card && batch > 2 && free < batch * kWindowBytes + kSpare) batch /= 2;
        if (!listener_ || listener_->windows() != batch) {
            listener_.reset();
            listener_ = std::make_unique<Listener>(w_, dev_, batch);
        }
        Impression full, half;
        listener_->run(sound_, full, mode == Mode::Mix ? &half : nullptr, card && free >= batch * kWindowBytes + kSpare + kept(mode, seconds), part(step, 0.02, mode == Mode::Mix ? 0.86 : 0.94));
        listener_->rest();

        const std::vector<Note> heard = read_notes(full, limits_);
        out.heard                     = heard.size();
        std::vector<Note> notes       = repairer_.run(full, heard, nullptr);
        full.last.reset();
        for (Note & n : notes) n.end = std::max(n.end, n.start + 0.03);
        if (mode == Mode::Mix) {
            if (step) step(0.89);
            out.tracks = grouper_.run(sound_, half, notes, limits_, part(step, 0.89, 1.0));
        } else if (!notes.empty()) {
            Track t;
            t.name = "notes";
            for (const Note & n : notes) t.notes.push_back({ std::max(n.start, 0.0), std::max(n.end, 0.02), n.pitch, 100 });
            std::stable_sort(t.notes.begin(), t.notes.end(), [](const Hit & a, const Hit & b) { return a.on < b.on; });
            out.tracks.push_back(std::move(t));
        }
        for (Track & t : out.tracks) {
            loudness(t);
            for (Hit & h : t.notes) {
                h.on *= faster;
                h.off *= faster;
            }
        }
        if (step) step(1.0);
    }

    // the model only knows how sure it is, how hard a note was played has to come from the sound
    void loudness(Track & t) const {
        std::vector<float> level, power;
        for (const Hit & h : t.notes) level.push_back(sound_.level(h.on, std::min(h.off, h.on + 0.12), h.pitch - kLowest));
        std::vector<float> order = level;
        std::sort(order.begin(), order.end());
        const float loud = order[order.size() * 9 / 10];
        for (size_t i = 0; i < level.size(); i++) t.notes[i].vel = std::clamp(nearest(104 + 2.0 * (level[i] - loud)), 28, 120);
    }

    static constexpr int kTurn = 3200;

    hsvc::Device              dev_;
    hsvc::Weights             w_;
    Limits                    limits_;
    Spectrum                  sound_;
    Repairer                  repairer_;
    Grouper                   grouper_;
    Drummer                   drummer_;
    std::unique_ptr<Listener> listener_;
};

}  // namespace runo::midi
