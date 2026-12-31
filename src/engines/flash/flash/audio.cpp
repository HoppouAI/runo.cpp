// the only translation unit that includes the acemusic headers, their statics live here
#include "flash/audio.h"

#include "audio-decoder.h"
#include "audio-projector.h"
#include "dit-generate.h"
#include "dit-lora.h"
#include "hissyfilter.h"
#include "ms2-encoder.h"
#include "spec-encoder.h"
#include "translator.h"

#include <chrono>
#include <deque>
#include <filesystem>
#include <mutex>
#include <new>
#include <stdexcept>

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
    Ms2Encoder     ms2;
    Hissyfilter    hissy;
    AudioProjector projector;
    TextCache      prompts, lyrics;
    bool         loaded = false;
    std::mutex   mutex;
    std::string  dit_path, decoder_path, device, decoder_device;
    bool         split = false;  // the decoder got its own gpu
    bool         decoder_in = false;
    bool         ensure_locked(Audio & self, std::string * err);
    void         ensure_decoder_locked(Audio & self);
    void         drop_decoder_locked();
};

// once split the shared backend is the decoder's card, so it always comes back to the same one
void Audio::Impl::ensure_decoder_locked(Audio & self) {
    if (decoder_in) return;
    if (split && self.before_decoder) self.before_decoder(self.decoder_bytes());
    audio_decoder_load(&decoder, decoder_path.c_str());
    decoder_in = true;
}

void Audio::Impl::drop_decoder_locked() {
    if (!decoder_in) return;
    audio_decoder_free(&decoder);
    decoder.~AudioDecoder();
    new (&decoder) AudioDecoder{};
    decoder_in = false;
}

bool Audio::Impl::ensure_locked(Audio & self, std::string * err) {
    if (loaded) return true;
    if (dit_path.empty()) {
        if (err) *err = "the dit and decoder were never configured";
        return false;
    }
    if (self.before_load) self.before_load(self.weight_bytes());
    const auto started = std::chrono::steady_clock::now();
    if (!device.empty() && !backend_set_device(device.c_str())) {
        if (err) *err = "unknown ggml device " + device;
        return false;
    }
    dit_load(&dit, dit_path.c_str());
    if (!decoder_device.empty() && decoder_device != device) {
        if (!backend_set_device(decoder_device.c_str())) {
            if (err) *err = "unknown ggml device " + decoder_device;
            return false;
        }
        // the dit keeps its own copy of the shared backend, a fresh cache gives the decoder its own gpu
        g_backend_cache = {};
        g_backend_refs  = 0;
        split           = true;
    }
    ensure_decoder_locked(self);
    loaded = true;
    fprintf(stderr, "[flash] dit and decoder loaded in %.1f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count());
    return true;
}

Audio::Audio() : d(new Impl) {}

Audio::~Audio() {
    translator_free(&d->translator);
    spec_encoder_free(&d->encoder);
    ms2_encoder_free(&d->ms2);
    hissy_free(&d->hissy);
    audio_projector_free(&d->projector);
    if (d->loaded) {
        d->drop_decoder_locked();
        dit_free(&d->dit);
    }
}

bool Audio::load(const std::string & dit, const std::string & decoder, const std::string & device, std::string * err, const std::string & decoder_device) {
    return configure(dit, decoder, device, err, decoder_device) && ensure(err);
}

bool Audio::configure(const std::string & dit, const std::string & decoder, const std::string & device, std::string * err, const std::string & decoder_device) {
    std::lock_guard<std::mutex> lock(d->mutex);
    d->dit_path       = dit;
    d->decoder_path   = decoder;
    d->device         = device;
    d->decoder_device = decoder_device;
    // the small helpers load before the dit now, they should land on the same gpu
    // the backend keeps the pointer, so it has to be our copy and not the caller's
    if (!d->device.empty() && !backend_set_device(d->device.c_str())) {
        if (err) *err = "unknown ggml device " + device;
        return false;
    }
    return true;
}

bool Audio::loaded() const {
    return d->loaded;
}

bool Audio::ensure(std::string * err) {
    std::lock_guard<std::mutex> lock(d->mutex);
    return d->ensure_locked(*this, err);
}

bool Audio::can_unload() const {
    return !d->split;
}

void Audio::unload() {
    std::lock_guard<std::mutex> lock(d->mutex);
    if (!d->loaded || d->split) return;
    // the encodings outlive the dit, ones made with a lora must not
    if (!d->dit.lora.path.empty()) d->prompts.entries.clear(), d->lyrics.entries.clear();
    d->drop_decoder_locked();
    dit_free(&d->dit);
    d->dit.~Dit();
    new (&d->dit) Dit();
    d->loaded = false;
    fprintf(stderr, "[flash] dit and decoder unloaded\n");
}

bool Audio::decoder_apart() const {
    return d->split && d->decoder_in;
}

bool Audio::unload_decoder() {
    std::lock_guard<std::mutex> lock(d->mutex);
    if (!d->split || !d->decoder_in) return false;
    d->drop_decoder_locked();
    fprintf(stderr, "[flash] decoder unloaded from %s\n", d->decoder_device.c_str());
    return true;
}

size_t Audio::decoder_bytes() const {
    std::error_code ec;
    return (size_t) std::filesystem::file_size(d->decoder_path, ec) + ((size_t) 3600 << 20);
}

size_t Audio::weight_bytes() const {
    std::error_code ec;
    size_t          bytes = (size_t) std::filesystem::file_size(d->dit_path, ec);
    bytes += (size_t) std::filesystem::file_size(d->decoder_path, ec);
    // window activations and the decoder's working set, measured about 1.4 GB after a full song
    return bytes + ((size_t) 1550 << 20);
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

bool Audio::load_ms2(const std::string & path) {
    std::lock_guard<std::mutex> lock(d->mutex);
    return d->ms2.loaded || ms2_encoder_load(&d->ms2, path.c_str());
}

bool Audio::has_encoder() const {
    return d->encoder.loaded || d->ms2.loaded;
}

bool Audio::load_hissy(const std::string & path) {
    std::lock_guard<std::mutex> lock(d->mutex);
    return d->hissy.loaded || hissy_load(&d->hissy, path.c_str());
}

bool Audio::has_hissy() const {
    return d->hissy.loaded;
}

void Audio::dehiss(std::vector<float> & pcm, float strength) {
    std::lock_guard<std::mutex> lock(d->mutex);
    const auto                  started = std::chrono::steady_clock::now();
    hissy_run(&d->hissy, pcm, strength);
    fprintf(stderr, "[flash] hissyfilter at %.2f on %.1f s of audio in %.1f s\n", strength, (double) pcm.size() / 2 / SAMPLE_RATE,
            std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count());
}

std::string Audio::encoder_name() const {
    return d->ms2.loaded ? "ms2" : d->encoder.loaded ? "v2" : "";
}

std::vector<float> Audio::encode(std::vector<float> pcm) {
    std::lock_guard<std::mutex> lock(d->mutex);
    const auto                  started = std::chrono::steady_clock::now();
    const double                seconds = (double) pcm.size() / 2 / SAMPLE_RATE;
    std::vector<float>          latent;
    const char *                used = "v2";
    if (d->ms2.loaded && !d->decoder_path.empty()) {
        // ms2 renders its bass through the decoder, a private copy loads when the dit and decoder are out
        AudioDecoder   spare   = {};
        const bool     borrow  = d->decoder_in;
        AudioDecoder * decoder = &d->decoder;
        if (!borrow) {
            audio_decoder_load(&spare, d->decoder_path.c_str());
            decoder = &spare;
        }
        try {
            latent = ms2_encoder_run(&d->ms2, decoder, d->encoder.loaded ? pcm : std::move(pcm));
            used   = "ms2";
        } catch (const std::exception & e) {
            fprintf(stderr, "[flash] ms2 encoder failed (%s), using v2\n", e.what());
        }
        if (!borrow) audio_decoder_free(&spare);
    }
    if (latent.empty()) {
        if (!d->encoder.loaded) throw std::runtime_error("no song encoder could run");
        latent = spec_encoder_run(&d->encoder, std::move(pcm));
    }
    fprintf(stderr, "[flash] encoded %.1f s of audio in %.1f s with %s\n", seconds, std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count(), used);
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
    return d->loaded ? ggml_backend_name(d->dit.backends.backend) : d->device.empty() ? "auto (not loaded)" : d->device + " (not loaded)";
}

std::string Audio::decoder_device() const {
    if (d->split) return d->decoder_device + (d->decoder_in ? "" : " (not loaded)");
    return d->loaded ? ggml_backend_name(d->decoder.backends.backend) : d->decoder_device.empty() ? device() : d->decoder_device + " (not loaded)";
}

std::vector<float> Audio::denoise(const DitJob & job) {
    std::lock_guard<std::mutex> lock(d->mutex);
    std::string                 err;
    if (!d->ensure_locked(*this, &err)) throw std::runtime_error(err);
    // the text towers can carry the lora too, so cached encodings go when it changes, also when the new one fails to load
    auto forget = [&] { d->prompts.entries.clear(), d->lyrics.entries.clear(); };
    try {
        if (dit_use_lora(&d->dit, job.lora.path, job.lora.scale)) forget();
    } catch (...) {
        forget();
        throw;
    }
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
    std::string                 err;
    if (!d->ensure_locked(*this, &err)) throw std::runtime_error(err);
    d->ensure_decoder_locked(*this);
    const double       conv = d->decoder.seconds_graph, istft = d->decoder.seconds_istft;
    std::vector<float> pcm  = audio_decoder_decode(&d->decoder, latent.data(), frames, start_sample, first_piece);
    fprintf(stderr, "[flash] decoded %.1f s of audio: convs %.1f s, istft %.1f s\n", (double) pcm.size() / 2 / SAMPLE_RATE,
            d->decoder.seconds_graph - conv, d->decoder.seconds_istft - istft);
    return pcm;
}

}  // namespace flash
