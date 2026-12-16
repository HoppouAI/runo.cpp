#include "common/audio.h"

#define MINIMP3_IMPLEMENTATION
#define MINIMP3_FLOAT_OUTPUT
#include "minimp3/minimp3.h"

#define DR_FLAC_IMPLEMENTATION
#define DR_FLAC_NO_STDIO
#include "dr_libs/dr_flac.h"

#include "mp3enc/mp3enc.h"

#include <algorithm>
#include <cstdio>
#include <cstring>

namespace yue2 {

namespace {

// xing/info frame with a lame tag, gives the gapless delay and padding in samples
bool mp3_gapless_tag(const uint8_t * f, int frame_bytes, int * delay, int * padding) {
    if (frame_bytes < 4 || f[0] != 0xFF || (f[1] & 0xE0) != 0xE0) return false;
    const bool mpeg1 = (f[1] & 0x18) == 0x18;
    const bool mono  = (f[3] & 0xC0) == 0xC0;
    int        off   = 4 + (mpeg1 ? (mono ? 17 : 32) : (mono ? 9 : 17)) + ((f[1] & 1) ? 0 : 2);
    if (off + 8 > frame_bytes) return false;
    if (memcmp(f + off, "Xing", 4) != 0 && memcmp(f + off, "Info", 4) != 0) return false;
    const uint32_t flags = ((uint32_t) f[off + 4] << 24) | ((uint32_t) f[off + 5] << 16) | ((uint32_t) f[off + 6] << 8) | f[off + 7];
    int            tag   = off + 8 + ((flags & 1) ? 4 : 0) + ((flags & 2) ? 4 : 0) + ((flags & 4) ? 100 : 0) + ((flags & 8) ? 4 : 0);
    *delay = *padding = 0;
    if (tag < frame_bytes && f[tag] && tag + 24 <= frame_bytes) {
        *delay   = ((f[tag + 21] << 4) | (f[tag + 22] >> 4)) + 529;
        *padding = std::max(0, (((f[tag + 22] & 0xF) << 8) | f[tag + 23]) - 529);
    }
    return true;
}

}  // namespace

bool mp3_decode(const uint8_t * data, size_t size, Audio & out, std::string * err) {
    mp3dec_t dec;
    mp3dec_init(&dec);
    mp3dec_frame_info_t info;
    std::vector<float>  pcm(MINIMP3_MAX_SAMPLES_PER_FRAME);
    out = Audio{};
    size_t pos = 0;
    int    delay = 0, padding = 0;
    bool   first = true;
    while (pos < size) {
        int samples = mp3dec_decode_frame(&dec, data + pos, (int) (size - pos), pcm.data(), &info);
        if (info.frame_bytes == 0) {
            break;
        }
        const uint8_t * frame     = data + pos + info.frame_offset;
        const int       frame_len = info.frame_bytes - info.frame_offset;
        pos += (size_t) info.frame_bytes;
        if (samples == 0) {
            continue;
        }
        if (first) {
            first = false;
            if (mp3_gapless_tag(frame, frame_len, &delay, &padding)) continue;
        }
        if (out.channels == 0) {
            out.channels    = info.channels;
            out.sample_rate = info.hz;
        }
        if (info.channels != out.channels) {
            if (err) *err = "mp3 channel count changes mid stream";
            return false;
        }
        out.samples.insert(out.samples.end(), pcm.begin(), pcm.begin() + (size_t) samples * info.channels);
    }
    if (out.channels > 0 && (delay > 0 || padding > 0)) {
        const size_t ch     = (size_t) out.channels;
        const size_t frames = out.samples.size() / ch;
        const size_t head   = std::min(frames, (size_t) delay);
        const size_t tail   = std::min(frames - head, (size_t) padding);
        out.samples.erase(out.samples.end() - (long) (tail * ch), out.samples.end());
        out.samples.erase(out.samples.begin(), out.samples.begin() + (long) (head * ch));
    }
    if (out.samples.empty()) {
        if (err) *err = "no mp3 frames decoded";
        return false;
    }
    return true;
}

bool flac_decode(const uint8_t * data, size_t size, Audio & out, std::string * err) {
    unsigned int channels = 0, rate = 0;
    drflac_uint64 frames = 0;
    float *       pcm    = drflac_open_memory_and_read_pcm_frames_f32(data, size, &channels, &rate, &frames, nullptr);
    if (!pcm) {
        if (err) *err = "flac decode failed";
        return false;
    }
    out.sample_rate = (int) rate;
    out.channels    = (int) channels;
    out.samples.assign(pcm, pcm + frames * channels);
    drflac_free(pcm, nullptr);
    return true;
}

bool audio_read_memory(const uint8_t * data, size_t size, Audio & out, std::string * err) {
    if (size >= 12 && memcmp(data, "RIFF", 4) == 0) {
        return wav_decode(data, size, out, err);
    }
    if (size >= 4 && memcmp(data, "fLaC", 4) == 0) {
        return flac_decode(data, size, out, err);
    }
    if (mp3_decode(data, size, out, nullptr)) {
        return true;
    }
    if (err) *err = "unrecognised audio container (wav, mp3 and flac are supported)";
    return false;
}

bool audio_read_file(const std::string & path, Audio & out, std::string * err) {
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) {
        if (err) *err = "cannot open " + path;
        return false;
    }
    fseek(f, 0, SEEK_END);
    long len = ftell(f);
    fseek(f, 0, SEEK_SET);
    std::vector<uint8_t> bytes((size_t) (len > 0 ? len : 0));
    size_t               got = bytes.empty() ? 0 : fread(bytes.data(), 1, bytes.size(), f);
    fclose(f);
    if (got != bytes.size()) {
        if (err) *err = "short read on " + path;
        return false;
    }
    return audio_read_memory(bytes.data(), bytes.size(), out, err);
}

std::vector<uint8_t> audio_encode_mp3(const Audio & audio, int bitrate_kbps) {
    std::vector<uint8_t> out;
    Audio                src = audio;
    if (src.sample_rate != 48000 && src.sample_rate != 44100 && src.sample_rate != 32000) {
        src = audio_resample(src, 48000);
    }
    if (src.channels > 2) {
        src = audio_to_stereo(src);
    }
    mp3enc_t * enc = mp3enc_init(src.sample_rate, src.channels, bitrate_kbps);
    if (!enc) {
        return out;
    }
    const int          block = 1152 * 16;
    std::vector<float> planar((size_t) block * src.channels);
    int64_t            frames = src.frames();
    for (int64_t start = 0; start < frames; start += block) {
        int n = (int) std::min<int64_t>(block, frames - start);
        for (int c = 0; c < src.channels; c++) {
            for (int i = 0; i < n; i++) {
                planar[(size_t) c * n + i] = src.samples[(size_t) (start + i) * src.channels + c];
            }
        }
        int             size  = 0;
        const uint8_t * bytes = mp3enc_encode(enc, planar.data(), n, &size);
        out.insert(out.end(), bytes, bytes + size);
    }
    int             size  = 0;
    const uint8_t * bytes = mp3enc_flush(enc, &size);
    out.insert(out.end(), bytes, bytes + size);
    mp3enc_free(enc);
    return out;
}

}  // namespace yue2
