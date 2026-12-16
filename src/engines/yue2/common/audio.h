#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace yue2 {

struct Audio {
    int                sample_rate = 0;
    int                channels    = 0;
    std::vector<float> samples;  // interleaved

    int64_t frames() const { return channels ? (int64_t) samples.size() / channels : 0; }
    double  seconds() const { return sample_rate ? (double) frames() / sample_rate : 0.0; }
};

enum class WavFormat { Pcm16, Pcm24, Float32 };

bool                 audio_read_file(const std::string & path, Audio & out, std::string * err);
bool                 audio_read_memory(const uint8_t * data, size_t size, Audio & out, std::string * err);
std::vector<uint8_t> audio_encode_wav(const Audio & audio, WavFormat format);
std::vector<uint8_t> audio_encode_mp3(const Audio & audio, int bitrate_kbps);
bool                 audio_write_file(const std::string & path, const std::vector<uint8_t> & bytes, std::string * err);

Audio audio_to_mono(const Audio & audio);
Audio audio_to_stereo(const Audio & audio);
Audio audio_resample(const Audio & audio, int target_rate);
void  audio_clamp(Audio & audio, float limit = 1.0f);

// Decoders behind audio_read_memory, exposed for format sniffing tests.
bool wav_decode(const uint8_t * data, size_t size, Audio & out, std::string * err);
bool mp3_decode(const uint8_t * data, size_t size, Audio & out, std::string * err);
bool flac_decode(const uint8_t * data, size_t size, Audio & out, std::string * err);

}  // namespace yue2
