// turns singing or speech into text, cut at quiet spots and worked on several pieces at a time
#pragma once

#include "ear.h"
#include "pen.h"

#include <cmath>
#include <deque>
#include <memory>

namespace runo::words {

struct Piece {
    size_t      from = 0, to = 0;
    std::string language, text;
};

class Transcriber {
  public:
    Transcriber(const std::string & words, const std::string & audio, const std::string & device)
        : ear(audio, device), pen(words, device) {
        if (ear.size() != pen.size()) throw std::runtime_error("the two model files do not belong together");
    }
    size_t bytes() const { return ear.bytes() + pen.bytes(); }

    std::vector<Piece> run(const std::vector<float> & pcm, double seconds, const std::string & language, const std::string & hint, const std::function<void(double)> & step) {
        struct Job {
            size_t from, to;
            int    tries;
        };
        std::deque<Job> jobs;
        for (const auto & [from, to] : cut(pcm, 0, pcm.size(), (size_t) (seconds * kRate))) jobs.push_back({ from, to, 0 });
        std::vector<Piece> done;
        size_t             finished = 0;
        while (!jobs.empty()) {
            std::vector<Job> now;
            std::vector<Mel> mels;
            while (!jobs.empty() && now.size() < (size_t) Pen::kSeats) {
                const Job j = jobs.front();
                jobs.pop_front();
                if (quiet(pcm, j.from, j.to)) {
                    finished += j.to - j.from;
                    continue;
                }
                now.push_back(j);
                mels.push_back(mel.make(pcm.data() + j.from, j.to - j.from));
            }
            if (now.empty()) break;
            auto       tell = [&] { step(pcm.empty() ? 1.0 : (double) finished / (double) pcm.size()); };
            const auto rows = ear.hear(mels, tell);
            std::vector<const std::vector<float> *> views;
            for (const auto & r : rows) views.push_back(&r);
            std::vector<Written> said = pen.write(views, language, hint, tell);
            for (size_t i = 0; i < now.size(); i++) {
                const Job & j = now[i];
                // a piece that got stuck usually comes out fine in two halves
                if (said[i].looped && j.tries < 2 && j.to - j.from > (size_t) kRate * 8) {
                    for (const auto & [from, to] : cut(pcm, j.from, j.to, (j.to - j.from) / 2 + kRate)) jobs.push_back({ from, to, j.tries + 1 });
                    continue;
                }
                finished += j.to - j.from;
                if (!said[i].text.empty()) done.push_back({ j.from, j.to, said[i].language, said[i].text });
            }
        }
        std::sort(done.begin(), done.end(), [](const Piece & a, const Piece & b) { return a.from < b.from; });
        return done;
    }

  private:
    MelMaker mel;
    Ear      ear;
    Pen      pen;

    static bool quiet(const std::vector<float> & pcm, size_t from, size_t to) {
        double sum = 0;
        for (size_t i = from; i < to; i++) sum += (double) pcm[i] * pcm[i];
        return to <= from || std::sqrt(sum / (double) (to - from)) < 5e-4;
    }

    // the quietest tenth of a second within 5 seconds of where a piece would end
    static std::vector<std::pair<size_t, size_t>> cut(const std::vector<float> & pcm, size_t from, size_t to, size_t most) {
        std::vector<std::pair<size_t, size_t>> out;
        const size_t win = kRate / 10, reach = std::min<size_t>((size_t) kRate * 5, most / 4);
        while (to - from > most + reach) {
            const size_t left = from + most - reach, right = from + most + reach;
            double       sum = 0, best = 0;
            size_t       at = left;
            for (size_t i = left; i < left + win; i++) sum += std::abs(pcm[i]);
            best = sum;
            for (size_t i = left + win; i < right; i++) {
                sum += std::abs(pcm[i]) - std::abs(pcm[i - win]);
                if (sum < best) {
                    best = sum;
                    at   = i - win + 1;
                }
            }
            out.push_back({ from, at + win / 2 });
            from = at + win / 2;
        }
        if (to > from) out.push_back({ from, to });
        return out;
    }
};

}  // namespace runo::words
