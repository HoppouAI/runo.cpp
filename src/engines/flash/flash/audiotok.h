#pragma once

#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace flash {

// flash music tokens from projected audio rows, read by a finetuned copy of the lm that loads on first use
class AudioTok {
  public:
    AudioTok();
    ~AudioTok();
    void             configure(const std::string & lm, int gpu_layers, int threads, bool keep = false, const std::string & device = "");
    bool             available() const;
    std::string      version() const;  // changes when the lm file does, so callers can drop cached tokens
    int              width();
    // rows and slot come from Audio::project, rows are [frames, width]
    std::vector<int> run(const std::vector<float> & rows, const std::vector<float> & slot, const std::string & caption, const std::string & lyrics, std::string * err);

  private:
    std::vector<int> run_loaded(const std::vector<float> & rows, const std::vector<float> & slot, const std::string & caption, const std::string & lyrics, std::string * err);
    struct Impl;
    std::unique_ptr<Impl> d;
    std::mutex            busy;
};

}  // namespace flash
