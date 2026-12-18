// codes to plan by inverting the lm, idea from Serveurperso's "Codes to plan" in acemusic.cpp
#include "flash/describe.h"
#include "flash/song.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <set>
#include <stdexcept>
#include <thread>
#include <tuple>

namespace flash {

namespace {

const char * SHARPS[] = { "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B" };
const char * FLATS[]  = { "", "D♭", "", "E♭", "", "", "G♭", "", "A♭", "", "B♭", "" };
const char * LANGS[]  = { "", "unknown", "en", "es", "pt", "ja", "fr", "ru", "ko", "de", "it", "zh" };
const char * METERS[] = { "4", "3", "2", "6" };
const char * GENRES[] = { "pop", "rock", "hip hop", "trap", "r&b", "soul", "funk", "disco", "house", "techno", "edm", "drum and bass", "dubstep",
                          "synth-pop", "indie pop", "indie rock", "alternative rock", "pop punk", "punk rock", "metal", "hard rock", "folk", "country",
                          "blues", "jazz", "lofi hip hop", "ambient", "classical", "orchestral", "reggae", "latin pop", "k-pop", "hyperpop", "gospel", "cinematic" };
const char * PARTS[]  = { "808 bass", "trap hi-hats", "drum machine beat", "acoustic drums", "electric guitar", "distorted electric guitars", "acoustic guitar",
                          "piano", "electric piano", "synth bass", "bass guitar", "walking bass", "synth pads", "synth leads", "arpeggiated synths", "strings",
                          "brass", "choir", "organ", "fiddle", "flute", "saxophone", "vinyl crackle", "auto-tuned vocals", "vocal ad-libs", "handclaps",
                          "banjo", "harmonica" };
const char * VOICES[] = { "male vocals", "female vocals", "male rap vocals", "female rap vocals", "male and female vocals" };

struct Plan {
    std::string bpm, caption, keyscale, language, timesignature;
    std::string asked;  // the user turn's caption that this plan answers
};

struct Cancelled : std::runtime_error {
    Cancelled() : std::runtime_error("cancelled") {}
};

std::string trimmed(const std::string & s) {
    const size_t a = s.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return "";
    return s.substr(a, s.find_last_not_of(" \t\r\n") - a + 1);
}

}  // namespace

DescribeResult describe(Lm & lm, const DescribeRequest & req, const DescribeProgress & progress, const CancelFn & cancelled) {
    const auto began = std::chrono::steady_clock::now();
    const int  first = lm.token_id("<|00000|>"), last = lm.token_id("<|32767|>");
    const int  think = lm.token_id("</think>"), eos = lm.token_id("<|endoftext|>"), end = lm.token_id("<|im_end|>");
    if (first < 0 || last - first != 32767 || think < 0) throw std::runtime_error("the tokenizer has no music tokens");
    if (req.codes.size() < 50) throw std::runtime_error("need at least 2 seconds of music codes");

    const size_t used = std::min(req.codes.size(), (size_t) (std::max(2.0, req.window) * 25));
    std::vector<int> codes;
    for (size_t i = 0; i < used; i++) codes.push_back(first + std::clamp(req.codes[i], 0, 32767));
    const std::string duration = std::to_string((long long) std::lround(req.codes.size() / 25.0));
    const std::string lyrics   = user_lyrics(req.lyrics);
    const bool        sung     = lyrics.find("[Instrumental]") == std::string::npos;

    DescribeResult out;
    int            planned = 0;
    auto tick = [&](const char * stage) {
        if (cancelled && cancelled()) throw Cancelled();
        if (progress) progress(stage, out.passes, std::max(planned, out.passes + 1));
    };

    auto plan_text = [&](const Plan & p) {
        return "<think>\nbpm: " + p.bpm + "\ncaption: " + plan_caption(p.caption) + "\nduration: " + duration + "\nkeyscale: " + p.keyscale + "\n" +
               (p.language.empty() ? std::string() : "language: " + p.language + "\n") + "timesignature: " + p.timesignature + "\n</think>";
    };
    auto user_turn = [&](const Plan & p) {
        if (req.user == "none") return std::string("NO USER INPUT");
        return "# Caption\n" + (p.asked.empty() ? p.caption : p.asked) + "\n\n" + lyrics + "\n\n# Reference\nnone\nuse_abc: false";
    };
    // log probability of a plan field's value given everything before it, settles ties like 83 against 166 bpm
    std::map<std::string, double> priors;
    auto prior = [&](const Plan & p, const std::string & field) {
        std::string  text = chat_prompt(user_turn(p)) + plan_text(p);
        const size_t line = text.find("\n" + field + ": ", text.find("<think>"));
        if (line == std::string::npos) return 0.0;
        const size_t a = line + field.size() + 3;
        text.resize(text.find('\n', a) + 1);
        auto hit = priors.find(text);
        if (hit != priors.end()) return hit->second;
        const std::vector<int> ids = lm.tokenize(text);
        size_t offset = 0, k = 0;
        for (; k < ids.size(); k++) {
            offset += lm.detokenize({ ids[k] }).size();
            if (offset > a) break;
        }
        const std::vector<float> lp = lm.score(ids, std::max<size_t>(k, 1), -1, -1, cancelled);
        double sum = 0;
        for (float v : lp) sum += v;
        priors[text] = sum;
        return sum;
    };
    std::map<std::string, double> seen;
    size_t                        span = codes.size();  // the coarse sweeps only read the start
    auto codes_score = [&](const Plan & p) {
        const std::string text = chat_prompt(user_turn(p)) + plan_text(p) + "\n\n";
        const std::string key  = std::to_string(span) + text;
        auto              hit  = seen.find(key);
        if (hit != seen.end()) return hit->second;
        tick("score");
        std::vector<int> ids  = lm.tokenize(text);
        const size_t     from = ids.size();
        ids.insert(ids.end(), codes.begin(), codes.begin() + span);
        const std::vector<float> lp = lm.score(ids, from, first, last, cancelled);
        if (lp.empty()) {
            if (cancelled && cancelled()) throw Cancelled();
            throw std::runtime_error("the language model could not score the codes");
        }
        double sum = 0;
        for (float v : lp) sum += v;
        out.passes++;
        seen[key] = sum;
        return sum;
    };

    Plan   best{ "120", "", "C major", sung ? "en" : "", "4", "" };
    double top = -1e30;
    // field is what the sweep changes, ranked is filled with every value's score
    auto sweep = [&](const char * field, std::string Plan::*slot, const std::vector<std::string> & values, bool weigh,
                     std::vector<std::pair<double, std::string>> * ranked = nullptr) {
        const Plan base = best;
        top             = -1e30;
        for (auto & v : values) {
            Plan p  = base;
            p.*slot = v;
            if (slot == &Plan::caption) p.asked = v;
            const double s = codes_score(p) + (weigh ? prior(p, field) : 0.0);
            out.tried.push_back({ field, v.substr(0, 80), s / (double) span });
            if (ranked) ranked->push_back({ s, v });
            if (s > top) top = s, best = p;
        }
    };

    const size_t coarse = std::min<size_t>(codes.size(), 500);
    planned = 35 + 5 + std::max(1, req.captions) * 2 + 1 + 60 + 21 + 4 + 25 + 14;
    span    = coarse;
    std::vector<std::pair<double, std::string>> genres;
    std::vector<std::string>                    words;
    for (const char * g : GENRES) words.push_back(std::string("A ") + g + " track.");
    sweep("genre", &Plan::caption, words, false, &genres);
    std::sort(genres.rbegin(), genres.rend());
    std::string genre = genres[0].second.substr(2, genres[0].second.size() - 9);

    std::string voice = "instrumental";
    if (sung) {
        words.clear();
        for (const char * v : VOICES) words.push_back("A " + genre + " track with " + v + ".");
        std::vector<std::pair<double, std::string>> voices;
        sweep("voice", &Plan::caption, words, false, &voices);
        std::sort(voices.rbegin(), voices.rend());
        voice = voices[0].second.substr(voices[0].second.find(" with ") + 6);
        voice.pop_back();
    }
    // then the parts one at a time, each stays only if the codes like it better
    const std::string lead = sung ? std::string(strchr("aeiou", genre[0]) ? "An " : "A ") + genre + " track with " + voice
                                  : std::string(strchr("aeiou", genre[0]) ? "An " : "A ") + genre + " instrumental track";
    auto with_parts = [&](const std::vector<std::string> & parts) {
        std::string s = lead;
        for (size_t i = 0; i < parts.size(); i++) s += (i == 0 ? ", featuring " : i + 1 == parts.size() ? " and " : ", ") + parts[i];
        return s + ".";
    };
    std::vector<std::string> parts;
    {
        Plan p   = best;
        p.caption = p.asked = with_parts({});
        double current = codes_score(p);
        std::vector<std::pair<double, std::string>> first_round;
        std::vector<std::string>                    pool(std::begin(PARTS), std::end(PARTS));
        for (int round = 0; round < 4 && !pool.empty(); round++) {
            std::pair<double, std::string> pick = { -1e30, "" };
            for (auto & part : pool) {
                auto trial = parts;
                trial.push_back(part);
                p.caption = p.asked = with_parts(trial);
                const double s = codes_score(p);
                out.tried.push_back({ "part", part, s / (double) span });
                if (round == 0) first_round.push_back({ s, part });
                if (s > pick.first) pick = { s, part };
            }
            if (pick.first <= current) break;
            current = pick.first;
            parts.push_back(pick.second);
            if (round == 0) {
                std::sort(first_round.rbegin(), first_round.rend());
                pool.clear();
                for (size_t i = 1; i < std::min<size_t>(9, first_round.size()); i++) pool.push_back(first_round[i].second);
            } else {
                pool.erase(std::find(pool.begin(), pool.end(), pick.second));
            }
        }
        best.caption = best.asked = with_parts(parts);
    }
    const std::string tags = with_parts(parts);

    // tempo and meter together on the start of the song, a waltz at 167 only wins when 3 is in the plan too
    span = coarse;
    std::set<int> bpms;
    for (int b = 60; b <= 200; b += 5) bpms.insert(b);
    std::vector<std::tuple<double, int, std::string>> pairs;
    {
        const Plan base = best;
        for (const char * m : { "4", "3" }) {
            for (int b : bpms) {
                Plan p          = base;
                p.bpm           = std::to_string(b);
                p.timesignature = m;
                const double s  = codes_score(p) + prior(p, "bpm") + prior(p, "timesignature");
                out.tried.push_back({ "bpm", p.bpm + " in " + m, s / (double) span });
                pairs.push_back({ s, b, m });
            }
        }
    }
    std::sort(pairs.rbegin(), pairs.rend());
    span = codes.size();
    top  = -1e30;
    std::set<std::pair<int, std::string>> fine;
    for (size_t i = 0; i < std::min<size_t>(3, pairs.size()); i++)
        for (int d = -3; d <= 3; d++) fine.insert({ std::get<1>(pairs[i]) + d, std::get<2>(pairs[i]) });
    // half and double the leader too, 83 and 166 score almost the same and only the prior tells them apart
    for (int b : { (std::get<1>(pairs[0]) + 1) / 2, std::get<1>(pairs[0]) * 2 })
        if (b >= 40 && b <= 240)
            for (int d = -2; d <= 2; d++) fine.insert({ b + d, std::get<2>(pairs[0]) });
    {
        const Plan base = best;
        for (auto & [b, m] : fine) {
            Plan p          = base;
            p.bpm           = std::to_string(b);
            p.timesignature = m;
            const double s  = codes_score(p) + prior(p, "bpm") + prior(p, "timesignature");
            out.tried.push_back({ "bpm", p.bpm + " in " + m, s / (double) span });
            if (s > top) top = s, best = p;
        }
    }
    sweep("timesignature", &Plan::timesignature, std::vector<std::string>(std::begin(METERS), std::end(METERS)), true);

    // flash writes full captions with the song in the reference slot, started for it so the genre cannot wander off
    std::string reference;
    for (int c : codes) reference += lm.detokenize({ c });
    const std::string opening = std::string(strchr("aeiou", genre[0]) ? "An " : "A ") + genre + " track";
    const std::vector<int> start = lm.tokenize("<think>\nbpm: " + best.bpm + "\ncaption: " + opening);
    std::vector<int> ask  = lm.tokenize(chat_prompt("# Caption\n" + tags + "\n\n" + lyrics + "\n\n# Reference\n" + reference + "\nuse_abc: false"));
    std::vector<int> deaf = lm.tokenize(chat_prompt("# Caption\n" + tags + "\n\n" + lyrics + "\n\n# Reference\nnone\nuse_abc: false"));
    ask.insert(ask.end(), start.begin(), start.end());
    deaf.insert(deaf.end(), start.begin(), start.end());
    // leaning on the reference makes the words follow this song instead of flash's usual picks
    std::vector<Lane> lanes;
    if (lm.guide_lanes() > 0 && req.lean > 1.0) lanes.push_back({ deaf, req.lean, nullptr });
    std::vector<std::string> captions = { tags };
    {
        // every free slot writes one, their steps share a decode
        tick("caption");
        const int                n = std::max(1, req.captions);
        std::vector<std::string> texts(n);
        std::vector<char>        paused(n, 0);
        std::vector<std::string> errors(n);
        std::vector<std::thread> writers;
        for (int k = 0; k < n; k++) {
            writers.emplace_back([&, k] {
                const int slot = lm.take_slot();
                try {
                    Recipe r;
                    r.seed        = req.seed + (uint64_t) k * 7919;
                    r.limit       = 512;
                    r.top_k       = 30;
                    r.top_p       = 0.9;
                    r.block_first = first;
                    r.block_last  = last;
                    r.stops       = { think, eos };
                    if (end >= 0 && end != eos) r.stops.push_back(end);
                    texts[k]         = "<think>\nbpm: " + best.bpm + "\ncaption: " + opening;
                    SampleResult res = lm.sample(r, ask, [&](int, const std::string & piece) {
                        texts[k] += piece;
                        return true;
                    }, cancelled, lanes, slot);
                    paused[k] = res.end == SampleEnd::Paused;
                } catch (const std::exception & e) {
                    errors[k] = e.what();
                }
                lm.give_slot(slot);
            });
        }
        for (auto & w : writers) w.join();
        if (cancelled && cancelled()) throw Cancelled();
        for (int k = 0; k < n; k++) {
            if (paused[k]) throw Cancelled();
            if (!errors[k].empty()) throw std::runtime_error(errors[k]);
            try {
                auto meta = read_plan(texts[k] + "</think>");
                if (meta.count("caption") && !trimmed(meta["caption"]).empty()) captions.push_back(meta["caption"]);
            } catch (const std::exception & e) {
                fprintf(stderr, "[describe] caption %d unusable: %s\n", k, e.what());
            }
        }
    }
    std::string description;
    {
        const Plan base = best;
        top             = -1e30;
        double wordy    = -1e30;
        for (auto & c : captions) {
            Plan p    = base;
            p.caption = c;
            p.asked   = tags;
            const double s = codes_score(p);
            out.tried.push_back({ "caption", c.substr(0, 80), s / (double) span });
            if (s > top) top = s, best = p;
            if (c != tags && s > wordy) wordy = s, description = c;
        }
    }

    std::vector<std::string> keys;
    for (const char * mode : { " major", " minor" })
        for (const char * k : SHARPS) keys.push_back(std::string(k) + mode);
    sweep("keyscale", &Plan::keyscale, keys, true);
    for (int i = 0; i < 12; i++) {
        if (!*FLATS[i] || best.keyscale.rfind(std::string(SHARPS[i]) + " ", 0) != 0) continue;
        sweep("keyscale", &Plan::keyscale, { best.keyscale, std::string(FLATS[i]) + best.keyscale.substr(best.keyscale.find(' ')) }, true);
        break;
    }

    // flash's prior picks among the languages, then the codes decide whether the line is there at all
    {
        std::pair<double, std::string> pick = { -1e30, "en" };
        for (auto it = std::begin(LANGS) + 1; it != std::end(LANGS); ++it) {
            Plan p     = best;
            p.language = *it;
            const double s = prior(p, "language");
            out.tried.push_back({ "language prior", *it, s });
            if (s > pick.first) pick = { s, *it };
        }
        sweep("language", &Plan::language, { pick.second, "" }, false);
    }

    out.plan     = plan_text(best);
    out.metadata = read_plan(out.plan);
    out.metadata["tags"] = tags;
    if (!description.empty()) out.metadata["description"] = description;
    out.score    = codes_score(best) / (double) codes.size();
    out.seconds  = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
    if (progress) progress("done", out.passes, out.passes);
    fprintf(stderr, "[describe] %d passes over %zu codes in %.1f s: %s, %s bpm, %s, %s beats, %s\n", out.passes, codes.size(), out.seconds, tags.c_str(),
            best.bpm.c_str(), best.keyscale.c_str(), best.timesignature.c_str(), best.language.empty() ? "no language" : best.language.c_str());
    return out;
}

}  // namespace flash
