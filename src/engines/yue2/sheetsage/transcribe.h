#pragma once

#include "common/audio.h"
#include "sheetsage/decoder.h"
#include "sheetsage/encoder.h"
#include "sheetsage/events.h"
#include "sheetsage/model.h"
#include "sheetsage/refine.h"

#include <functional>
#include <string>
#include <vector>

namespace yue2::sheetsage {

struct WindowPlan {
    double start           = 0.0;
    double end             = 0.0;
    double accept_start    = 0.0;
    double accept_end      = 0.0;
    double prefix_end      = 0.0;
    double generation_stop = -1.0;  // < 0 means no stop time
};

std::vector<WindowPlan> sliding_window_plan(double duration, double window, double overlap, double lookahead);

// the real tempo, bars and key when the caller knows them, the audio has to start on a bar line
struct KnownGrid {
    double      bpm     = 0.0;  // 0 = not known, the decoded beats are used
    int         beats   = 4;
    double      seconds = 0.0;  // where the music ends, 0 = end of the audio
    std::string key;            // like A:minor, empty keeps the decoded keys
};

struct TranscribeOptions {
    double overlap_seconds   = 200.0;
    double lookahead_seconds = 100.0;
    double max_seconds       = 0.0;  // 0 = whole file
    bool   melody_only       = false;
    std::string model;  // which transcriber gguf the service loads, empty takes the refined one when it is there
    KnownGrid   grid;
};

struct Progress {
    std::string stage;
    int         window  = 0;
    int         windows = 0;
    int         tokens  = 0;
};

struct WindowRecord {
    WindowPlan plan;
    int        prefix_tokens   = 0;
    int        tokens          = 0;
    int        events          = 0;
    int        accepted_events = 0;
    double     elapsed_seconds = 0.0;
};

struct Transcription {
    double                   duration_seconds = 0.0;
    std::vector<std::string> prompts;
    std::vector<Event>       events;
    std::vector<WindowRecord> windows;
    std::vector<std::string>  warnings;
    double                    elapsed_seconds = 0.0;
};

class Transcriber {
  public:
    explicit Transcriber(const Model & model);
    bool ready(std::string * err);
    bool analyze(const Audio & audio, const TranscribeOptions & options, const std::function<void(const Progress &)> & progress,
                 const std::function<bool()> & cancelled, Transcription & out, std::string * err);
    void release();  // drops decoder caches and compute buffers, weights stay

  private:
    bool generate_window(const std::vector<float> & memory, int n_memory, const std::vector<int> & prefix, double stop_time,
                         const FrameTables * tables, const std::function<void(int)> & on_tokens, const std::function<bool()> & cancelled,
                         std::vector<int> & tokens, bool * hit_limit, std::string * err);

    const Model & model_;
    Encoder       encoder_;
    Decoder       decoder_;
    bool          ready_ = false;
};

extern const std::vector<std::string> FULL_TASK_PROMPTS;
extern const std::vector<std::string> REFINED_TASK_PROMPTS;

}  // namespace yue2::sheetsage
