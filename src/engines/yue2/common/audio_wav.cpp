#include "common/audio.h"

#include <cmath>
#include <cstdio>
#include <cstring>

namespace yue2 {

namespace {

uint32_t rd32(const uint8_t * p) {
    return (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24);
}

uint16_t rd16(const uint8_t * p) {
    return (uint16_t) (p[0] | (p[1] << 8));
}

void wr32(std::vector<uint8_t> & out, uint32_t v) {
    out.push_back((uint8_t) v);
    out.push_back((uint8_t) (v >> 8));
    out.push_back((uint8_t) (v >> 16));
    out.push_back((uint8_t) (v >> 24));
}

void wr16(std::vector<uint8_t> & out, uint16_t v) {
    out.push_back((uint8_t) v);
    out.push_back((uint8_t) (v >> 8));
}

float clamp1(float v) {
    return v < -1.0f ? -1.0f : (v > 1.0f ? 1.0f : v);
}

}  // namespace

bool wav_decode(const uint8_t * data, size_t size, Audio & out, std::string * err) {
    if (size < 12 || memcmp(data, "RIFF", 4) != 0 || memcmp(data + 8, "WAVE", 4) != 0) {
        if (err) *err = "not a RIFF/WAVE file";
        return false;
    }
    size_t   pos = 12;
    uint16_t format = 0, channels = 0, bits = 0;
    uint32_t rate = 0;
    bool     have_fmt = false;
    while (pos + 8 <= size) {
        const uint8_t * chunk = data + pos;
        uint32_t        len   = rd32(chunk + 4);
        size_t          body  = pos + 8;
        if (memcmp(chunk, "fmt ", 4) == 0 && body + 16 <= size) {
            format   = rd16(data + body);
            channels = rd16(data + body + 2);
            rate     = rd32(data + body + 4);
            bits     = rd16(data + body + 14);
            if (format == 0xFFFE && len >= 40) {
                format = rd16(data + body + 24);
            }
            have_fmt = true;
        } else if (memcmp(chunk, "data", 4) == 0) {
            if (!have_fmt || channels == 0 || bits == 0) {
                if (err) *err = "wav data chunk before fmt";
                return false;
            }
            size_t avail = size - body;
            size_t bytes = len < avail ? len : avail;
            size_t bps   = bits / 8;
            size_t n     = bytes / bps;
            out.sample_rate = (int) rate;
            out.channels    = channels;
            out.samples.resize(n);
            const uint8_t * s = data + body;
            for (size_t i = 0; i < n; i++, s += bps) {
                float v;
                if (format == 3 && bits == 32) {
                    float f;
                    memcpy(&f, s, 4);
                    v = f;
                } else if (format == 3 && bits == 64) {
                    double d;
                    memcpy(&d, s, 8);
                    v = (float) d;
                } else if (bits == 16) {
                    v = (float) (int16_t) rd16(s) / 32768.0f;
                } else if (bits == 24) {
                    int32_t x = (int32_t) ((s[0] << 8) | (s[1] << 16) | (s[2] << 24)) >> 8;
                    v         = (float) x / 8388608.0f;
                } else if (bits == 32) {
                    v = (float) (int32_t) rd32(s) / 2147483648.0f;
                } else if (bits == 8) {
                    v = ((float) s[0] - 128.0f) / 128.0f;
                } else {
                    if (err) *err = "unsupported wav sample format";
                    return false;
                }
                out.samples[i] = v;
            }
            return true;
        }
        pos = body + len + (len & 1);
    }
    if (err) *err = "wav has no data chunk";
    return false;
}

std::vector<uint8_t> audio_encode_wav(const Audio & audio, WavFormat format) {
    std::vector<uint8_t> out;
    uint16_t             bits  = format == WavFormat::Pcm16 ? 16 : (format == WavFormat::Pcm24 ? 24 : 32);
    uint16_t             tag   = format == WavFormat::Float32 ? 3 : 1;
    uint32_t             bytes = (uint32_t) (audio.samples.size() * bits / 8);
    out.reserve(44 + bytes);
    out.insert(out.end(), { 'R', 'I', 'F', 'F' });
    wr32(out, 36 + bytes);
    out.insert(out.end(), { 'W', 'A', 'V', 'E', 'f', 'm', 't', ' ' });
    wr32(out, 16);
    wr16(out, tag);
    wr16(out, (uint16_t) audio.channels);
    wr32(out, (uint32_t) audio.sample_rate);
    wr32(out, (uint32_t) (audio.sample_rate * audio.channels * bits / 8));
    wr16(out, (uint16_t) (audio.channels * bits / 8));
    wr16(out, bits);
    out.insert(out.end(), { 'd', 'a', 't', 'a' });
    wr32(out, bytes);
    for (float sample : audio.samples) {
        float v = clamp1(sample);
        if (format == WavFormat::Pcm16) {
            wr16(out, (uint16_t) (int16_t) lrintf(v * 32767.0f));
        } else if (format == WavFormat::Pcm24) {
            int32_t x = (int32_t) lrintf(v * 8388607.0f);
            out.push_back((uint8_t) x);
            out.push_back((uint8_t) (x >> 8));
            out.push_back((uint8_t) (x >> 16));
        } else {
            uint32_t bitsf;
            memcpy(&bitsf, &v, 4);
            wr32(out, bitsf);
        }
    }
    return out;
}

bool audio_write_file(const std::string & path, const std::vector<uint8_t> & bytes, std::string * err) {
    FILE * f = fopen(path.c_str(), "wb");
    if (!f) {
        if (err) *err = "cannot write " + path;
        return false;
    }
    size_t written = fwrite(bytes.data(), 1, bytes.size(), f);
    fclose(f);
    if (written != bytes.size()) {
        if (err) *err = "short write to " + path;
        return false;
    }
    return true;
}

Audio audio_to_mono(const Audio & audio) {
    if (audio.channels == 1) {
        return audio;
    }
    Audio out;
    out.sample_rate = audio.sample_rate;
    out.channels    = 1;
    int64_t frames  = audio.frames();
    out.samples.resize((size_t) frames);
    for (int64_t i = 0; i < frames; i++) {
        float acc = 0.0f;
        for (int c = 0; c < audio.channels; c++) {
            acc += audio.samples[(size_t) (i * audio.channels + c)];
        }
        out.samples[(size_t) i] = acc / (float) audio.channels;
    }
    return out;
}

Audio audio_to_stereo(const Audio & audio) {
    if (audio.channels == 2) {
        return audio;
    }
    Audio mono = audio_to_mono(audio);
    Audio out;
    out.sample_rate = audio.sample_rate;
    out.channels    = 2;
    out.samples.resize(mono.samples.size() * 2);
    for (size_t i = 0; i < mono.samples.size(); i++) {
        out.samples[2 * i]     = mono.samples[i];
        out.samples[2 * i + 1] = mono.samples[i];
    }
    return out;
}

void audio_clamp(Audio & audio, float limit) {
    for (float & v : audio.samples) {
        v = v < -limit ? -limit : (v > limit ? limit : v);
    }
}

}  // namespace yue2
