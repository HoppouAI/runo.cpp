// rvc: sings one recording again with an rvc voice, ported from RVC.cpp
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "../hsvc/content.h"
#include "../hsvc/rmvpe.h"

namespace rvc {

struct Options {
    int speaker = 0;
    float pitch = 0;        // semitones
    float index = 0.75f;    // how far to lean on the training takes, 0 to 1
    float protect = 0.33f;  // how much of that breaths and consonants get, 0.5 is all of it
    float loudness = 0;     // how far the volume follows the recording, 0 to 1
    bool noise = true;
    uint64_t seed = 0;
    std::function<void(const char * stage, double done)> progress;
    std::function<bool()> cancelled;
};

struct Cancelled : std::runtime_error {
    Cancelled() : std::runtime_error("cancelled") {}
};

// what a voice file says about itself, without loading it
struct Info {
    std::string name, version, embedder;
    int rate = 0, speakers = 1, epoch = 0, step = 0;
    bool indexed = false;
};

Info read_info(const std::string & path);
bool is_voice(const std::string & path);

// the content encoder a voice was trained with, spin v2 comes from the hsvc file and contentvec from its own
struct Listener {
    hsvc::Weights content_weights, pitch_weights;
    hsvc::Content content;
    hsvc::Rmvpe pitch;

    Listener(const std::string & content_file, bool spin, const std::string & pitch_file, hsvc::Device & dev)
        : content_weights(content_file, spin ? "hsvc-shared" : "rvc-content", &dev), pitch_weights(pitch_file, "hsvc-rmvpe", &dev), content(content_weights), pitch(pitch_weights) {}

    size_t bytes() const { return content_weights.bytes() + pitch_weights.bytes(); }
};

class Voice {
public:
    Voice(const std::string & path, hsvc::Device & dev);
    ~Voice();

    size_t bytes() const;
    // any rate in, 48 kHz out with the same length
    std::vector<float> convert(hsvc::Device & dev, const Listener & ears, const std::vector<float> & wav, int rate, const Options & opt);

private:
    struct Parts;
    std::unique_ptr<Parts> parts_;
};

}
