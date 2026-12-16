#include "sheetsage/transcribe.h"

#include "common/log.h"
#include "sheetsage/mel.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <memory>

namespace yue2::sheetsage {

const std::vector<std::string> FULL_TASK_PROMPTS    = { "timestamp", "downbeat_meter", "structure", "key", "chord_full", "melody_full" };
const std::vector<std::string> REFINED_TASK_PROMPTS = { "timestamp", "downbeat_meter", "structure", "key", "chord_detail", "melody_full" };

namespace {

constexpr double RESUME_BACKOFF = 5.0;
constexpr int    MAX_RESUMES    = 4;

double now_seconds() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// the beat about 5 s before where a window that filled the context stopped, < 0 when not worth resuming
double resume_point(const std::vector<Event> & events, const WindowPlan & w) {
    std::vector<double> beats;
    for (const Event & e : events) {
        if (e.has(Field::Rhythm) && e.time >= w.accept_start) beats.push_back(e.time);
    }
    if (beats.empty() || beats.back() >= w.accept_end - 1.0) return -1.0;
    double cut = -1.0;
    for (double t : beats) {
        if (t <= beats.back() - RESUME_BACKOFF) cut = t;
    }
    return cut > w.accept_start + 1.0 ? cut : -1.0;
}

}  // namespace

std::vector<WindowPlan> sliding_window_plan(double duration, double window, double overlap, double lookahead) {
    std::vector<WindowPlan> plan;
    double hop = window - overlap;
    double start = 0.0, accepted = 0.0;
    while (true) {
        bool       last = start + window >= duration - 1e-6;
        WindowPlan w;
        w.start           = start;
        w.end             = std::min(duration, start + window);
        w.accept_start    = accepted;
        w.accept_end      = last ? duration : start + window - lookahead;
        w.prefix_end      = accepted;
        w.generation_stop = last ? -1.0 : window - lookahead;
        plan.push_back(w);
        if (last) {
            return plan;
        }
        accepted = w.accept_end;
        start    = std::min(start + hop, duration - window);
    }
}

Transcriber::Transcriber(const Model & model) : model_(model), encoder_(model), decoder_(model) {}

bool Transcriber::ready(std::string * err) {
    if (!ready_) {
        ready_ = decoder_.init(model_.hparams().max_output_len + 1, err);
    }
    return ready_;
}

void Transcriber::release() {
    decoder_.release();
    encoder_.release();
    ready_ = false;
}

bool Transcriber::generate_window(const std::vector<float> & memory, int n_memory, const std::vector<int> & prefix, double stop_time,
                                  const FrameTables * tables, const std::function<void(int)> & on_tokens,
                                  const std::function<bool()> & cancelled, std::vector<int> & tokens, bool * hit_limit, std::string * err) {
    const Vocab & vocab = model_.vocab();
    if (!decoder_.begin_window(memory, n_memory, err)) {
        return false;
    }
    tokens = prefix;
    if (!tokens.empty() && tokens.back() == Vocab::EOS) {
        tokens.pop_back();
    }
    *hit_limit = true;
    std::unique_ptr<Rescorer> rescorer;
    if (tables) rescorer = std::make_unique<Rescorer>(model_, *tables, tokens);
    GrammarState state(vocab);
    auto         out_it = std::find(tokens.begin(), tokens.end(), Vocab::OUT);
    for (auto it = out_it + 1; it != tokens.end(); ++it) {
        state.update(*it);
    }
    std::vector<float>   logits;
    std::vector<uint8_t> allowed;
    std::vector<int>     pending = tokens;
    const int            max_len = model_.hparams().max_output_len;
    while ((int) tokens.size() < max_len) {
        if (cancelled && cancelled()) {
            if (err) *err = "cancelled during transcription";
            return false;
        }
        if (!decoder_.forward(pending, logits, err)) {
            return false;
        }
        state.allowed(allowed);
        if (rescorer) rescorer->apply(logits, allowed, state);
        int   best       = -1;
        float best_score = -INFINITY;
        for (int i = 0; i < vocab.n_tokens; i++) {
            if (allowed[(size_t) i] && logits[(size_t) i] > best_score) {
                best_score = logits[(size_t) i];
                best       = i;
            }
        }
        if (best < 0) {
            best = Vocab::EOS;
        }
        tokens.push_back(best);
        bool finished = state.update(best);
        if (rescorer) rescorer->update(best);
        if (!finished && stop_time >= 0 && vocab.type(best) == TokenType::Time && vocab.token_seconds(best) >= stop_time) {
            tokens.push_back(Vocab::EOS);
            finished = true;
        }
        if (tokens.size() % 64 == 0 && on_tokens) {
            on_tokens((int) tokens.size());
        }
        if (finished) {
            *hit_limit = false;
            break;
        }
        pending = { best };
    }
    if (tokens.back() != Vocab::EOS) {
        tokens.push_back(Vocab::EOS);
    }
    return true;
}

bool Transcriber::analyze(const Audio & input, const TranscribeOptions & options, const std::function<void(const Progress &)> & progress,
                          const std::function<bool()> & cancelled, Transcription & out, std::string * err) {
    if (!ready(err)) {
        return false;
    }
    const Hparams & hp    = model_.hparams();
    const Vocab &   vocab = model_.vocab();
    double          started = now_seconds();
    out                     = Transcription{};
    out.prompts             = model_.refined() ? REFINED_TASK_PROMPTS : FULL_TASK_PROMPTS;

    auto report = [&](const char * stage, int window, int windows, int tokens) {
        if (progress) {
            progress(Progress{ stage, window, windows, tokens });
        }
    };
    report("audio", 0, 0, 0);
    Audio mono = audio_resample(audio_to_mono(input), hp.sample_rate);
    if (options.max_seconds > 0) {
        size_t keep = (size_t) std::lround(options.max_seconds * hp.sample_rate);
        if (keep < mono.samples.size()) {
            mono.samples.resize(keep);
        }
    }
    if (mono.samples.size() < 1025) {
        if (err) *err = "audio must contain at least 1025 samples at 24 kHz";
        return false;
    }
    const double duration = (double) mono.samples.size() / hp.sample_rate;
    out.duration_seconds  = duration;
    std::vector<WindowPlan> plan = sliding_window_plan(duration, hp.window_seconds, options.overlap_seconds, options.lookahead_seconds);

    const int          window_samples = hp.window_samples();
    const bool         refined        = model_.refined();
    std::vector<float> segment, memory;
    FrameTables        tables;
    int                n_memory = 0, resumes = 0;
    size_t             encoded  = plan.size();
    double             resume   = -1.0;
    for (size_t index = 0; index < plan.size();) {
        WindowPlan w    = plan[index];
        double     tick = now_seconds();
        if (encoded != index) {
            report("encoding", (int) index + 1, (int) plan.size(), 0);
            size_t offset = (size_t) std::lround(w.start * hp.sample_rate);
            size_t count  = std::min((size_t) window_samples, mono.samples.size() - std::min(offset, mono.samples.size()));
            // the refined decoder learnt on windows encoded at their own length, sheetsage2 on zero padded ones
            segment.assign((size_t) (refined ? count : (size_t) window_samples), 0.0f);
            std::copy(mono.samples.begin() + (long) offset, mono.samples.begin() + (long) (offset + count), segment.begin());
            int                             n_frames = 0;
            std::vector<float>              mel      = mel_features(model_, segment, &n_frames);
            std::vector<std::vector<float>> features;
            if (!encoder_.encode(mel, n_frames, memory, &n_memory, err, refined ? &features : nullptr)) {
                return false;
            }
            encoder_.release();
            if (refined) {
                report("refining", (int) index + 1, (int) plan.size(), 0);
                refine_window(model_, features, n_memory, memory, n_memory, tables);
                const int real = std::min((int) ((count + (size_t) hp.frame_stride() - 1) / (size_t) hp.frame_stride()), hp.window_frames());
                if (real > n_memory) {
                    memory.resize((size_t) real * hp.dec_embd, 0.0f);
                    n_memory = real;
                }
            }
            encoded = index;
        }

        std::vector<int> prefix;
        int              base = 0;
        PrefixResult     pr;
        if (resume >= 0) {
            // the primed beat is already accepted
            w.accept_start = resume + 1e-3;
            pr             = build_overlap_prefix(out.events, vocab, out.prompts, resume, resume + 1e-3, w.start);
            resume         = -1.0;
        } else if (index > 0) {
            pr = build_overlap_prefix(out.events, vocab, out.prompts, w.start, w.prefix_end, w.start);
            // a dense overlap can fill the context, prime with a shorter later part of it instead
            double span = w.prefix_end - w.start;
            while (pr.found && (int) pr.tokens.size() >= hp.max_output_len - 128 && span > 5.0) {
                span /= 2;
                pr = build_overlap_prefix(out.events, vocab, out.prompts, w.prefix_end - span, w.prefix_end, w.start);
            }
        }
        if (pr.found) {
            if ((int) pr.tokens.size() >= hp.max_output_len - 128) {
                if (err) *err = "overlap prefix fills the context; reduce overlap_seconds";
                return false;
            }
            prefix = pr.tokens;
            base   = pr.base_subbeat;
        }
        if (prefix.empty()) {
            prefix = vocab.prompt_prefix(out.prompts);
        }
        double stop = w.generation_stop >= 0 ? w.generation_stop : std::min(duration - w.start, hp.window_seconds);
        std::vector<int> tokens;
        bool             hit_limit = false;
        auto on_tokens = [&](int n) { report("decoding", (int) index + 1, (int) plan.size(), n); };
        if (!generate_window(memory, n_memory, prefix, stop, refined ? &tables : nullptr, on_tokens, cancelled, tokens, &hit_limit, err)) {
            return false;
        }
        Decoded     decoded;
        std::string warning;
        if (!decode_generated(vocab, tokens, decoded, &warning, err)) {
            return false;
        }
        if (!warning.empty()) {
            out.warnings.push_back(warning);
        }
        auto               lookup   = event_time_map(decoded, vocab, hp.window_seconds);
        std::vector<Event> accepted = stitch_window(decoded, vocab, lookup, w.start, w.accept_start, w.accept_end, duration, (int) index, base);
        out.events.insert(out.events.end(), accepted.begin(), accepted.end());

        WindowRecord record;
        record.plan            = w;
        record.prefix_tokens   = (int) prefix.size();
        record.tokens          = (int) tokens.size();
        record.events          = (int) decoded.events.size();
        record.accepted_events = (int) accepted.size();
        record.elapsed_seconds = now_seconds() - tick;
        out.windows.push_back(record);
        // a window that filled the context is decoded again from a beat shortly before where it stopped
        if (hit_limit || (int) tokens.size() >= hp.max_output_len - 64) {
            const double cut = resumes < MAX_RESUMES ? resume_point(out.events, w) : -1.0;
            if (cut >= 0) {
                out.events.erase(std::remove_if(out.events.begin(), out.events.end(), [cut](const Event & e) { return e.time > cut + 1e-6; }),
                                 out.events.end());
                resume = cut;
                resumes++;
                continue;
            }
            out.warnings.push_back("window " + std::to_string(index + 1) + " reached the token limit; inspect its token coverage");
        }
        report("window_complete", (int) index + 1, (int) plan.size(), (int) tokens.size());
        resumes = 0;
        index++;
    }
    std::stable_sort(out.events.begin(), out.events.end(), [](const Event & a, const Event & b) {
        return a.time != b.time ? a.time < b.time : a.global_subbeat < b.global_subbeat;
    });
    out.elapsed_seconds = now_seconds() - started;
    return true;
}

}  // namespace yue2::sheetsage
