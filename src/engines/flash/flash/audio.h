#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace flash {

constexpr int SAMPLE_RATE       = 48000;
constexpr int FRAME_RATE        = 25;
constexpr int SAMPLES_PER_FRAME = SAMPLE_RATE / FRAME_RATE;
constexpr int LATENT_DIM        = 128;

struct DitLoraPick {
    std::string path;  // empty is off
    float       scale = 0.0f;
};

struct DitJob {
    DitLoraPick          lora;
    std::vector<int32_t> music_tokens;
    std::vector<int32_t> prompt_ids, lyric_ids;
    std::vector<float>   reference;  // [rows, 128]
    std::vector<float>   tail;       // [rows, 128] held at the end, for repaints
    uint64_t             seed  = 0;
    int                  redo  = 0;
    int                  steps = 15;
    std::string          sampler = "ab3";
    bool                 full_context = false;
    std::vector<int32_t> vocal_tokens;       // experiment: a voice clip's music tokens for the dit's vocal slot
    float                vocal_scale = 1.0f;
    std::vector<float>   init;  // [frames, 128]
    float                init_noise = 1.0f;
};

class Audio {
  public:
    Audio();
    ~Audio();
    // device is a ggml device name like CUDA0, empty picks the best one
    bool        load(const std::string & dit, const std::string & decoder, const std::string & device, std::string * err, const std::string & decoder_device = "");
    // remembers the files without loading them, denoise and decode load them on first use
    bool        configure(const std::string & dit, const std::string & decoder, const std::string & device, std::string * err, const std::string & decoder_device = "");
    bool        loaded() const;
    bool        ensure(std::string * err);
    void        unload();  // a second gpu for the decoder keeps both loaded, the shared backend cannot be split again
    bool        can_unload() const;
    size_t      weight_bytes() const;
    bool        unload_decoder();       // only a decoder on its own gpu, the next decode loads it again
    bool        decoder_apart() const;  // true while it sits on its own gpu
    size_t      decoder_bytes() const;
    std::function<void(size_t bytes)> before_load;
    std::function<void(size_t bytes)> before_decoder;
    bool        load_translator(const std::string & path);
    bool        has_translator() const;
    // yue2 vae latent [frames, 64] in, flash latent [frames, 128] out
    std::vector<float> translate(const std::vector<float> & yue);
    bool               load_encoder(const std::string & path);
    bool               load_ms2(const std::string & path);  // preferred over the v2 encoder when both are in
    bool               has_encoder() const;
    std::string        encoder_name() const;
    bool               load_hissy(const std::string & path);
    bool               has_hissy() const;
    void               dehiss(std::vector<float> & pcm, float strength);  // interleaved stereo 48 khz in place
    // interleaved stereo 48 khz pcm in, flash latent [frames, 128] out
    std::vector<float> encode(std::vector<float> pcm);
    bool               load_projector(const std::string & path);
    bool               has_projector() const;
    // flash latent [frames, 128] in, audio tokenizer lm input rows [frames, 2048] out, plus its slot vector
    std::vector<float> project(const std::vector<float> & latent, std::vector<float> * slot);
    std::string device() const;
    std::string decoder_device() const;
    // [frames, 128] latent
    std::vector<float> denoise(const DitJob & job);
    // interleaved stereo pcm starting at start_sample of the window
    std::vector<float> decode(const std::vector<float> & latent, int frames, int64_t start_sample, bool first_piece);

  private:
    struct Impl;
    std::unique_ptr<Impl> d;
};

}  // namespace flash
