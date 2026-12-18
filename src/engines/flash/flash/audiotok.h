#pragma once

#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace flash {

class Lm;

// flash music tokens from projected audio rows, read by the main lm with the tokenizer lora or a merged copy that loads on first use
class AudioTok {
  public:
    AudioTok();
    ~AudioTok();
    void             configure(const std::string & lm, int gpu_layers, int threads, bool keep = false, const std::string & device = "");
    // the lora on the already loaded main lm, only taken when that lm runs at the depth the lora was trained at
    void             share(Lm * lm, const std::string & lora, int depth);
    bool             available() const;
    std::string      version() const;  // changes when the lm file does, so callers can drop cached tokens
    std::string      mode() const;     // lora, file or empty
    int              width();
    // rows and slot come from Audio::project, rows are [frames, width], spread > 0 skips tokens already picked in that many frames before
    std::vector<int> run(const std::vector<float> & rows, const std::vector<float> & slot, const std::string & caption, const std::string & lyrics, std::string * err, int spread = 0);
    struct Clip {
        std::vector<float> rows, slot;
        std::string        lyrics;
    };
    // several clips on one load, so a reference cut from a few sections does not reload the tokenizer per clip
    std::vector<std::vector<int>> run_clips(const std::vector<Clip> & clips, const std::string & caption, std::string * err, int spread = 0);
    std::function<void(size_t bytes, bool keep_lm)> before_load;  // the owner makes room, keep_lm when the main lm is borrowed

  private:
    std::vector<int> run_loaded(const std::vector<float> & rows, const std::vector<float> & slot, const std::string & caption, const std::string & lyrics, std::string * err, int spread);
    struct Impl;
    std::unique_ptr<Impl> d;
    std::mutex            busy;
};

}  // namespace flash
