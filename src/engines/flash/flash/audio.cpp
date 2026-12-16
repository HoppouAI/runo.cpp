// the only translation unit that includes the acemusic headers, their statics live here
#include "flash/audio.h"

#include "audio-decoder.h"
#include "audio-projector.h"
#include "dit-generate.h"
#include "spec-encoder.h"
#include "translator.h"

#include <chrono>
#include <deque>
#include <mutex>

namespace flash {

namespace {

struct TextCache {
    std::deque<std::pair<std::vector<int32_t>, std::vector<float>>> entries;
};

const std::vector<float> & encode_cached(Dit * dit, const DitTower & tower, const ggml_fp16_t * table, TextCache & cache, const std::vector<int32_t> & ids) {
    for (auto it = cache.entries.begin(); it != cache.entries.end(); ++it) {
        if (it->first == ids) {
            auto entry = *it;
            cache.entries.erase(it);
            cache.entries.push_back(std::move(entry));
            return cache.entries.back().second;
        }
    }
    cache.entries.emplace_back(ids, dit_encode_text(dit, tower, table, ids.data(), (int) ids.size()));
    if (cache.entries.size() > 8) cache.entries.pop_front();
    return cache.entries.back().second;
}

}  // namespace

struct Audio::Impl {
    Dit          dit;
    AudioDecoder decoder = {};
    Translator   translator;
    SpecEncoder    encoder;
    AudioProjector projector;
    TextCache      prompts, lyrics;
    bool         loaded = false;
    std::mutex   mutex;
};

Audio::Audio() : d(new Impl) {}

Audio::~Audio() {
    translator_free(&d->translator);
    spec_encoder_free(&d->encoder);
    audio_projector_free(&d->projector);
    if (d->loaded) {
        audio_decoder_free(&d->decoder);
        dit_free(&d->dit);
    }
}

bool Audio::load(const std::string & dit, const std::string & decoder, const std::string & device, std::string * err, const std::string & decoder_device) {
    if (!device.empty() && !backend_set_device(device.c_str())) {
        if (err) *err = "unknown ggml device " + device;
        return false;
    }
    dit_load(&d->dit, dit.c_str());
    if (!decoder_device.empty() && decoder_device != device) {
        if (!backend_set_device(decoder_device.c_str())) {
            if (err) *err = "unknown ggml device " + decoder_device;
            return false;
        }
        // the dit keeps its own copy of the shared backend, a fresh cache gives the decoder its own gpu
        g_backend_cache = {};
        g_backend_refs  = 0;
    }
    audio_decoder_load(&d->decoder, decoder.c_str());
    d->loaded = true;
    return true;
}

bool Audio::load_translator(const std::string & path) {
    std::lock_guard<std::mutex> lock(d->mutex);
    return d->translator.loaded || translator_load(&d->translator, path.c_str());
}

bool Audio::has_translator() const {
    return d->translator.loaded;
}

std::vector<float> Audio::translate(const std::vector<float> & yue) {
    std::lock_guard<std::mutex> lock(d->mutex);
    return translator_run(&d->translator, yue.data(), (int) (yue.size() / d->translator.yue_mean.size()));
}

bool Audio::load_encoder(const std::string & path) {
    std::lock_guard<std::mutex> lock(d->mutex);
    return d->encoder.loaded || spec_encoder_load(&d->encoder, path.c_str());
}

bool Audio::has_encoder() const {
    return d->encoder.loaded;
}

std::vector<float> Audio::encode(std::vector<float> pcm) {
    std::lock_guard<std::mutex> lock(d->mutex);
    const auto                  started = std::chrono::steady_clock::now();
    const double                seconds = (double) pcm.size() / 2 / SAMPLE_RATE;
    std::vector<float>          latent  = spec_encoder_run(&d->encoder, std::move(pcm));
    fprintf(stderr, "[flash] encoded %.1f s of audio in %.1f s\n", seconds, std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count());
    return latent;
}

bool Audio::load_projector(const std::string & path) {
    std::lock_guard<std::mutex> lock(d->mutex);
    return d->projector.loaded || audio_projector_load(&d->projector, path.c_str());
}

bool Audio::has_projector() const {
    return d->projector.loaded;
}

std::vector<float> Audio::project(const std::vector<float> & latent, std::vector<float> * slot) {
    std::lock_guard<std::mutex> lock(d->mutex);
    if (slot) *slot = d->projector.slot;
    return audio_projector_run(&d->projector, latent.data(), (int) (latent.size() / LATENT_DIM));
}

std::string Audio::device() const {
    return d->loaded ? ggml_backend_name(d->dit.backends.backend) : "";
}

std::string Audio::decoder_device() const {
    return d->loaded ? ggml_backend_name(d->decoder.backends.backend) : "";
}

std::vector<float> Audio::denoise(const DitJob & job) {
    std::lock_guard<std::mutex> lock(d->mutex);
    DitRequest                  r;
    r.prompt       = encode_cached(&d->dit, d->dit.prompt, d->dit.prompt_embed, d->prompts, job.prompt_ids);
    r.lyric        = encode_cached(&d->dit, d->dit.lyric, d->dit.lyric_embed, d->lyrics, job.lyric_ids);
    r.music_tokens = job.music_tokens;
    r.reference    = job.reference;
    r.tail         = job.tail;
    r.seed         = job.seed;
    r.redo         = job.redo;
    r.steps        = job.steps;
    r.sampler      = job.sampler;
    r.full_context = job.full_context;
    r.init         = job.init;
    r.init_noise   = job.init_noise;
    d->dit.vocal_codes = job.vocal_tokens;
    d->dit.vocal_scale = job.vocal_scale;
    const auto         started = std::chrono::steady_clock::now();
    std::vector<float> latent  = dit_generate(&d->dit, r);
    fprintf(stderr, "[flash] dit wrote %zu frames in %.1f s\n", job.music_tokens.size(), std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count());
    return latent;
}

std::vector<float> Audio::decode(const std::vector<float> & latent, int frames, int64_t start_sample, bool first_piece) {
    std::lock_guard<std::mutex> lock(d->mutex);
    const double       conv = d->decoder.seconds_graph, istft = d->decoder.seconds_istft;
    std::vector<float> pcm  = audio_decoder_decode(&d->decoder, latent.data(), frames, start_sample, first_piece);
    fprintf(stderr, "[flash] decoded %.1f s of audio: convs %.1f s, istft %.1f s\n", (double) pcm.size() / 2 / SAMPLE_RATE,
            d->decoder.seconds_graph - conv, d->decoder.seconds_istft - istft);
    return pcm;
}

}  // namespace flash
