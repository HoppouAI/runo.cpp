// flash-server: HTTP server for ACE Music v1 Flash songs, same job api shape as yue2-server
#include "flash/audio.h"
#include "flash/audiotok.h"
#include "flash/describe.h"
#include "flash/lm.h"
#include "flash/master.h"
#include "flash/song.h"
#include "server/jobs.h"
#include "../../../server/bridge.h"
#include "../../../server/jobs.h"
#include "../../../server/memory.h"
#include "../../../server/routes.h"

#include <gguf.h>
#include <httplib.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <shared_mutex>
#include <string>
#include <thread>
#include <vector>

using json = nlohmann::json;
using namespace flash;
using namespace flash::server;

namespace {

const char * BOUNDARY = "flash-boundary";

// flash's own codes barely repeat within 2 s, send "spread": 0 for the plain frame by frame read
constexpr int DEFAULT_SPREAD = 50;

std::string part(const std::string & name, const std::string & mime, const std::string & body) {
    return std::string("--") + BOUNDARY + "\r\nContent-Disposition: form-data; name=\"" + name + "\"\r\nContent-Type: " + mime + "\r\n\r\n" + body + "\r\n";
}

std::string wav16(const float * pcm, size_t frames) {
    const uint32_t data = (uint32_t) (frames * 4);
    std::string    out(44 + data, '\0');
    auto           put32 = [&](size_t at, uint32_t v) { memcpy(&out[at], &v, 4); };
    auto           put16 = [&](size_t at, uint16_t v) { memcpy(&out[at], &v, 2); };
    memcpy(&out[0], "RIFF", 4);
    put32(4, 36 + data);
    memcpy(&out[8], "WAVEfmt ", 8);
    put32(16, 16);
    put16(20, 1);
    put16(22, 2);
    put32(24, SAMPLE_RATE);
    put32(28, SAMPLE_RATE * 4);
    put16(32, 4);
    put16(34, 16);
    memcpy(&out[36], "data", 4);
    put32(40, data);
    int16_t * dst = (int16_t *) &out[44];
    for (size_t i = 0; i < frames * 2; i++) {
        float v = std::max(-1.0f, std::min(1.0f, pcm[i]));
        dst[i]  = (int16_t) std::lrint(v * 32767.0f);
    }
    return out;
}

// model text can end up with a broken utf-8 byte, that should never throw away a finished song
std::string safe_dump(const json & j, const char * what) {
    try {
        return j.dump();
    } catch (const json::type_error & e) {
        fprintf(stderr, "[flash] %s had invalid utf-8, replaced it: %s\n", what, e.what());
        for (auto & [k, v] : j.items()) {
            if (!v.is_string()) continue;
            try {
                (void) v.dump();
            } catch (const json::type_error &) {
                const std::string & s   = v.get_ref<const std::string &>();
                std::string         hex;
                char                buf[4];
                for (unsigned char c : s) {
                    if (c >= 0x80) {
                        snprintf(buf, sizeof buf, "%02x ", c);
                        hex += buf;
                    }
                }
                fprintf(stderr, "[flash] field %s, high bytes: %s\n", k.c_str(), hex.substr(0, 300).c_str());
            }
        }
        return j.dump(-1, ' ', false, json::error_handler_t::replace);
    }
}

void json_error(httplib::Response & res, int code, const std::string & message) {
    res.status = code;
    res.set_content(json({ { "error", message } }).dump(), "application/json");
}

struct Models {
    std::string lm, drafter, dit, decoder, precision;
    int         loops = 2, max_loops = 3;
};

std::string pick_lm(const std::filesystem::path & dir, const std::string & bits) {
    std::vector<std::string> order;
    if (bits == "16") order = { "lm.gguf" };
    else if (bits == "8") order = { "lm-Q8_0.gguf", "lm.gguf" };
    else if (bits == "4") order = { "lm-Q4_K_M.gguf", "lm-Q8_0.gguf", "lm.gguf" };
    else order = { "lm.gguf", "lm-Q8_0.gguf", "lm-Q4_K_M.gguf" };
    for (auto & name : order) {
        if (std::filesystem::exists(dir / name)) return (dir / name).string();
    }
    return "";
}

// keep holds everything once loaded, fit loads on demand and drops the other model only when it would not fit, low holds one big model at a time
struct Residency {
    std::string            mode = "fit";
    int                    idle = 0;  // seconds without a job before everything unloads, 0 never
    std::string            device;
    std::string            audio_device;
    std::string            decoder_device;
    std::atomic<int>       own_renders{ 0 };  // songs our own dit and decoder render right now
    bool                   split = false;  // lm and dit on different cards, they never take turns
    std::shared_mutex      job;  // held while a job uses the models, songs share it, other engines only take memory when it is free
    int                    parallel = 2;
    std::atomic<long long> last_used{ 0 };
    std::atomic<int>       beside{ 0 };  // songs running with both models in, nothing gets unloaded under them
    std::atomic<bool>      quit{ false };
    std::thread            idler;
};

// songs that fit beside each other run freely, songs that swap models write together then render together, the two kinds never mix
struct Phases {
    std::mutex              mu;
    std::condition_variable cv;
    int                     beside = 0, writing = 0, waiting = 0, rendering = 0;
};

class Phase {
  public:
    Phase(Phases & p, Job & job) : p_(p), job_(job) {}

    ~Phase() {
        std::lock_guard<std::mutex> lock(p_.mu);
        if (int * n = count()) (*n)--;
        p_.cv.notify_all();
    }

    void enter(bool both) {
        std::unique_lock<std::mutex> lock(p_.mu);
        wait(lock, [&] { return both ? p_.writing + p_.waiting + p_.rendering == 0 : p_.beside == 0 && p_.waiting == 0 && p_.rendering == 0; });
        where_ = both ? Beside : Writing;
        (*count())++;
    }

    // the lm unloads for the render, so every song still writing finishes first
    void written() {
        std::unique_lock<std::mutex> lock(p_.mu);
        if (where_ != Writing) return;
        move(Waiting);
        wait(lock, [&] { return p_.writing == 0; });
        move(Rendering);
    }

  private:
    enum Where { Out, Beside, Writing, Waiting, Rendering };

    int * count() {
        switch (where_) {
            case Beside: return &p_.beside;
            case Writing: return &p_.writing;
            case Waiting: return &p_.waiting;
            case Rendering: return &p_.rendering;
            default: return nullptr;
        }
    }

    void move(Where to) {
        (*count())--;
        where_ = to;
        (*count())++;
        p_.cv.notify_all();
    }

    template <typename F> void wait(std::unique_lock<std::mutex> & lock, F ready) {
        while (!ready()) {
            if (job_.cancel.load()) throw std::runtime_error("cancelled");
            p_.cv.wait_for(lock, std::chrono::milliseconds(250));
        }
    }

    Phases & p_;
    Job &    job_;
    Where    where_ = Out;
};

// music tokens posted to /feed for a /render job, the render pulls them as they come
struct Feed {
    std::mutex              mu;
    std::condition_variable cv;
    std::vector<int>        tokens;
    size_t                  read = 0;
    bool                    done = false;
    std::chrono::steady_clock::time_point touched = std::chrono::steady_clock::now();
};

struct State {
    std::mutex                                   feeds_mu;
    std::map<std::string, std::shared_ptr<Feed>> feeds;
    Lm                      lm;
    Audio                   audio;
    AudioTok                audiotok;
    std::unique_ptr<Engine> engine;
    JobQueue                jobs{ 16 };
    Models                  models;
    std::filesystem::path   loras;
    std::string             version = "0.10.0";
    Residency               mem;
    Phases                  phases;
    std::mutex              lora_mu;
};

long long now_seconds() {
    return std::chrono::duration_cast<std::chrono::seconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// whole footprints, never what a model holds right after loading, the lm keeps growing once it samples
bool pair_fits(State & st, bool audio = true, double wait_seconds = 0) {
    if (st.mem.split) return true;
    const size_t lm_b = st.lm.on_gpu() ? st.lm.weight_bytes() : 0, audio_b = audio ? st.audio.weight_bytes() : 0;
    // loaded models still grow by their kv and window working set, two songs on a 12 GB card peaked 400 MB short of full
    const size_t grow = (st.lm.loaded() && st.lm.on_gpu() ? (size_t) 1300 << 20 : 0) + (audio && st.audio.loaded() ? (size_t) 1550 << 20 : 0) + ((size_t) 768 << 20);
    const size_t need = (st.lm.loaded() ? 0 : lm_b) + (st.audio.loaded() ? 0 : audio_b) + grow;
    const bool   fits = runo::memory_make_room("flash", need, st.mem.device, wait_seconds);
    if (!fits)
        fprintf(stderr, "[flash] running the language model and dit together needs about %.0f MB more, %.0f MB free, they take turns\n", (double) need / 1048576.0,
                (double) runo::memory_free(st.mem.device) / 1048576.0);
    return fits;
}

// called right before the lm or the dit loads
void make_room(State & st, bool for_lm, size_t need) {
    const std::string & dev = for_lm || st.mem.audio_device.empty() ? st.mem.device : st.mem.audio_device;
    fprintf(stderr, "[flash] loading the %s needs about %.0f MB, %.0f MB free on %s\n", for_lm ? "language model" : "dit and decoder", (double) need / 1048576.0,
            (double) runo::memory_free(dev) / 1048576.0, dev.empty() ? "the first gpu" : dev.c_str());
    // the estimates run a bit short on big render windows, a few MB of slack spilled the dit into system memory
    const size_t headroom = (size_t) 1024 << 20;
    if (!st.mem.split && st.mem.mode != "keep" && (st.mem.mode == "low" || (st.mem.beside == 0 && runo::memory_free(dev) < need + headroom))) {
        if (for_lm) st.audio.unload();
        else if (st.lm.on_gpu()) st.lm.unload();
    }
    if (!runo::memory_make_room("flash", need, dev))
        fprintf(stderr, "[flash] only %.0f MB free for %.0f MB of %s, it may spill into system memory\n", (double) runo::memory_free(dev) / 1048576.0, (double) need / 1048576.0,
                for_lm ? "language model" : "dit and decoder");
}

// yue2 may still be rendering on the decoder's card, then the decoder waits for it
void make_room_decoder(State & st, size_t need) {
    if (!runo::memory_make_room("flash", need, st.mem.decoder_device, 900))
        fprintf(stderr, "[flash] only %.0f MB free for %.0f MB of decoder on %s\n", (double) runo::memory_free(st.mem.decoder_device) / 1048576.0, (double) need / 1048576.0,
                st.mem.decoder_device.c_str());
}

// /tokenize holds the job lock, so our dit can go, and the lm too unless the tokenizer borrows it
void make_room_audiotok(State & st, size_t need, bool keep_lm) {
    const size_t want = need + ((size_t) 512 << 20);
    if (runo::memory_make_room("flash", want, st.mem.device)) return;
    if (st.mem.mode != "keep") {
        if (!st.mem.split && st.audio.can_unload()) st.audio.unload();
        if (!keep_lm && runo::memory_free(st.mem.device) < want && st.lm.on_gpu()) st.lm.unload();
    }
    if (!runo::memory_make_room("flash", want, st.mem.device, 900))
        fprintf(stderr, "[flash] only %.0f MB free for %.0f MB of audio tokenizer, it may spill into system memory\n", (double) runo::memory_free(st.mem.device) / 1048576.0,
                (double) want / 1048576.0);
}

// for other engines: drops whatever is loaded unless a job is using it
size_t release_idle(State & st) {
    std::unique_lock<std::shared_mutex> lock(st.mem.job, std::try_to_lock);
    if (!lock.owns_lock()) return 0;
    const size_t held = (st.lm.loaded() && st.lm.on_gpu() ? st.lm.weight_bytes() : 0) + (st.audio.loaded() && st.audio.can_unload() ? st.audio.weight_bytes() : 0) +
                        (st.audio.decoder_apart() ? st.audio.decoder_bytes() : 0);
    st.lm.unload();
    st.audio.unload();
    st.audio.unload_decoder();
    return held;
}

std::function<void(Job &)> guarded(State & st, std::function<void(Job &)> fn, bool shared = false) {
    return [&st, fn, shared](Job & jb) {
        std::shared_lock<std::shared_mutex> some(st.mem.job, std::defer_lock);
        std::unique_lock<std::shared_mutex> all(st.mem.job, std::defer_lock);
        if (shared) some.lock();
        else all.lock();
        st.mem.last_used = now_seconds();
        fn(jb);
        st.mem.last_used = now_seconds();
    };
}

struct LoraPick {
    std::string name, path;
    float       scale = 0.0f;
};

// how many times the lm runs its middle block for this song, fractions work, 0 is the --loop-depth one
float pick_loops(const State & st, const json & j) {
    if (!j.contains("loops") || j["loops"].is_null()) return 0.0f;
    const float loops = j["loops"].is_number() ? j["loops"].get<float>() : -1.0f;
    if (loops == 0.0f) return 0.0f;
    if (!(loops >= 1.0f && loops <= (float) st.models.max_loops)) throw std::runtime_error("loops must be a number from 1 to " + std::to_string(st.models.max_loops));
    return loops;
}

void use_lm(State & st, const LoraPick & lora, float loops) {
    std::string err;
    if (!st.lm.use_lora(lora.path, lora.scale, &err) || !st.lm.use_passes(loops, &err)) throw std::runtime_error(err);
}

// only plain names inside the loras folder, with or without the extension, key is lora for the lm or dit_lora for the dit
LoraPick pick_lora(const State & st, const json & j, const std::string & key = "lora") {
    LoraPick p;
    p.name = j.value(key, std::string());
    if (p.name.empty()) return p;
    if (st.loras.empty()) throw std::runtime_error("this server was started without --loras");
    if (p.name.find_first_of("/\\") != std::string::npos || p.name.find("..") != std::string::npos) throw std::runtime_error(key + " must be a file name in the loras folder");
    for (const char * ext : { "", ".safetensors", ".gguf", "/adapter_model.safetensors" }) {
        const auto f = st.loras / (p.name + ext);
        if (std::filesystem::is_regular_file(f)) {
            p.path = f.string();
            break;
        }
    }
    if (p.path.empty()) throw std::runtime_error("no lora named " + p.name + " in the loras folder");
    p.scale = (float) std::clamp(j.value(key + "_scale", 1.0), 0.0, 2.0);
    return p;
}

LoraPick pick_dit_lora(const State & st, const json & j, SongRequest & song) {
    const LoraPick p = pick_lora(st, j, "dit_lora");
    song.dit_lora    = { p.path, p.scale };
    return p;
}

// renderer "yue2" sends the music tokens through yue2's renderer and vae instead of flash's dit and decoder
struct Outside {
    bool        on = false;
    std::string tags, lyrics, model, vae, solver;
    int         steps = 0;
    std::vector<int>   ref_tokens;
    std::vector<float> ref_latents;
};

Outside parse_outside(const json & j) {
    Outside o;
    const std::string renderer = j.value("renderer", std::string("flash"));
    if (renderer != "flash" && renderer != "yue2") throw std::runtime_error("renderer must be flash or yue2");
    o.on = renderer == "yue2";
    if (!o.on) return o;
    if (!runo::yue2_renderer()) throw std::runtime_error("the yue2 renderer needs the yue2 engine running in this server");
    const json y = j.contains("yue2") && j["yue2"].is_object() ? j["yue2"] : json::object();
    o.tags   = y.value("tags", std::string());
    o.lyrics = y.value("lyrics", std::string());
    o.model  = y.value("model", std::string());
    o.vae    = y.value("vae", std::string());
    o.solver = y.value("solver", std::string());
    o.steps  = std::clamp(y.value("steps", 0), 0, 200);
    if (y.contains("ref_tokens") && y.contains("ref_latents")) {
        o.ref_tokens  = y["ref_tokens"].get<std::vector<int>>();
        o.ref_latents = y["ref_latents"].get<std::vector<float>>();
        if (o.ref_latents.size() != o.ref_tokens.size() * 64) throw std::runtime_error("yue2 ref_latents must hold 64 values per ref token");
    }
    return o;
}

SongRequest parse_request(const json & j) {
    SongRequest r;
    r.caption = j.value("caption", j.value("style", std::string()));
    r.lyrics  = j.value("lyrics", std::string());
    if (r.caption.empty()) throw std::runtime_error("caption is required");
    r.keep_caption = j.value("keep_caption", false);
    auto num = [&](const char * k) -> std::optional<double> {
        if (!j.contains(k) || j[k].is_null()) return std::nullopt;
        if (j[k].is_number()) return j[k].get<double>();
        if (j[k].is_string() && !j[k].get<std::string>().empty()) return std::stod(j[k].get<std::string>());
        return std::nullopt;
    };
    r.duration     = num("duration");
    r.max_duration = num("max_duration");
    r.bpm          = num("bpm");
    if (r.duration && (*r.duration <= 0)) r.duration.reset();
    if (r.bpm && (*r.bpm <= 0 || *r.bpm > 300)) throw std::runtime_error("bpm must be between 1 and 300");
    r.keyscale      = j.value("keyscale", std::string());
    r.timesignature = j.value("timesignature", std::string());
    if (j.contains("timesignature") && j["timesignature"].is_number()) r.timesignature = std::to_string(j["timesignature"].get<int>());
    long long seed = j.value("seed", -1LL);
    if (seed < 0) seed = (long long) (std::random_device{}() & 0x7fffffff);
    r.seed  = (uint64_t) seed;
    r.abc   = j.value("abc", true);
    r.score = j.value("score", std::string());
    if (!r.score.empty()) {
        std::string complete = completed_abc_prefix(r.score + "\n");
        if (complete.empty()) throw std::runtime_error("the score needs a K: header and at least one complete bar");
        r.score = complete;
        for (auto & [k, v] : score_metas(complete)) {
            if (k == "bpm" && !r.bpm) r.bpm = std::stod(v);
            if (k == "keyscale" && r.keyscale.empty()) r.keyscale = v;
            if (k == "timesignature" && r.timesignature.empty()) r.timesignature = v;
        }
    }
    std::string start = j.value("score_start", std::string());
    if (!start.empty() && r.score.empty()) {
        start.erase(std::remove(start.begin(), start.end(), '\r'), start.end());
        std::string complete = completed_abc_prefix(start + "\n");
        if (complete.empty()) throw std::runtime_error("the score start needs a K: header and at least one complete bar");
        r.score_start = complete + "\n";
        for (auto & [k, v] : score_metas(complete)) {
            if (k == "bpm" && !r.bpm) r.bpm = std::stod(v);
            if (k == "keyscale" && r.keyscale.empty()) r.keyscale = v;
            if (k == "timesignature" && r.timesignature.empty()) r.timesignature = v;
        }
    }
    r.sampler = j.value("sampler", std::string("ab3"));
    if (r.sampler != "ab3" && r.sampler != "euler" && r.sampler != "euler16" && r.sampler != "euler50" && r.sampler != "midpoint" && r.sampler != "er_sde") throw std::runtime_error("unknown sampler");
    r.steps = j.value("steps", r.sampler == "ab3" ? 15 : r.sampler == "euler50" ? 50 : 16);
    if (r.steps < 1 || r.steps > 100) throw std::runtime_error("steps must be 1 to 100");
    r.redo = j.value("redo", 16);
    if (r.redo != 12 && r.redo != 16 && r.redo != 32) throw std::runtime_error("redo must be 12, 16 or 32");
    r.stream      = j.value("stream", true);
    r.master      = j.value("master", false);
    r.music       = j.value("music", true);
    r.render      = j.value("render", true);
    r.latents     = j.value("latents", false);
    r.dehiss      = std::clamp(j.value("dehiss", 0.0f), 0.0f, 3.0f);
    r.plan        = j.value("plan", std::string());
    r.plan_only   = j.value("plan_only", false);
    r.prior_caption = j.value("prior_caption", std::string());
    r.prior_lyrics  = j.value("prior_lyrics", std::string());
    r.prior_plan    = j.value("prior_plan", std::string());
    r.prior_score   = j.value("prior_score", std::string());
    if (j.contains("prior_music") && j["prior_music"].is_array())
        for (auto & v : j["prior_music"]) r.prior_music.push_back(std::clamp(v.get<int>(), 0, 32767));
    if (j.contains("priors") && j["priors"].is_array())
        for (auto & p : j["priors"])
            r.priors.push_back({ p.value("caption", std::string()), p.value("lyrics", std::string()), p.value("plan", std::string()), p.value("score", std::string()) });
    r.prior_guidance = j.value("prior_guidance", 1.0);
    r.prior_stages   = j.value("prior_stages", std::string("abc"));
    if (!r.render || r.plan_only) r.stream = false;
    if (!r.music) {
        r.abc    = true;
        r.stream = false;
    }
    r.draft_text  = j.value("draft_text", 7);
    r.draft_music = j.value("draft_music", 0);
    r.draft_guided = j.value("draft_guided", true);
    r.guidance_within = j.value("guidance_within", false);
    r.reference   = j.value("reference", std::string());
    if (j.contains("reference_tokens") && j["reference_tokens"].is_array()) {
        for (auto & v : j["reference_tokens"]) {
            char buf[16];
            snprintf(buf, sizeof(buf), "<|%05d|>", std::clamp(v.get<int>(), 0, 32767));
            r.reference += buf;
        }
    }
    if (j.contains("vocal_tokens") && j["vocal_tokens"].is_array()) {
        for (auto & v : j["vocal_tokens"]) r.vocal_tokens.push_back(std::clamp(v.get<int>(), 0, 32767));
    }
    r.vocal_scale = j.value("vocal_scale", 1.0f);
    const bool given_latent = j.contains("prefix_latent") && j["prefix_latent"].is_array();
    const bool given_yue    = j.contains("prefix_yue") && j["prefix_yue"].is_array();
    if (j.contains("prefix_tokens") && j["prefix_tokens"].is_array() && (given_latent || given_yue)) {
        for (auto & v : j["prefix_tokens"]) r.prefix_tokens.push_back(std::clamp(v.get<int>(), 0, 32767));
        if (given_latent) r.prefix_latent = j["prefix_latent"].get<std::vector<float>>();
        else r.prefix_yue = j["prefix_yue"].get<std::vector<float>>();
        r.stream = true;
    }
    if (j.contains("suffix_tokens") && j["suffix_tokens"].is_array() && j.contains("suffix_latent") && j["suffix_latent"].is_array()) {
        for (auto & v : j["suffix_tokens"]) r.suffix_tokens.push_back(std::clamp(v.get<int>(), 0, 32767));
        r.suffix_latent = j["suffix_latent"].get<std::vector<float>>();
        if (r.suffix_latent.size() / 128 < r.suffix_tokens.size()) throw std::runtime_error("suffix_latent needs 128 numbers for every suffix token");
        if (r.suffix_tokens.empty()) throw std::runtime_error("suffix_tokens is empty");
        if (!r.prefix_yue.empty()) throw std::runtime_error("a repaint needs prefix_latent, not prefix_yue");
        r.stream = false;
    }
    if (j.contains("init_latent") && j["init_latent"].is_array()) {
        r.init_latent = j["init_latent"].get<std::vector<float>>();
        r.init_noise  = std::clamp(j.value("init_noise", 0.7f), 0.01f, 1.0f);
    }
    if (j.contains("render_reference_tokens") && j["render_reference_tokens"].is_array() && !j["render_reference_tokens"].empty()) {
        for (auto & v : j["render_reference_tokens"]) r.render_reference_tokens.push_back(std::clamp(v.get<int>(), 0, 32767));
        if (j.contains("render_reference_latent") && j["render_reference_latent"].is_array()) r.render_reference_latent = j["render_reference_latent"].get<std::vector<float>>();
        if (r.render_reference_latent.size() != r.render_reference_tokens.size() * 128) throw std::runtime_error("render_reference_latent needs 128 numbers for every render reference token");
        if (!r.prefix_tokens.empty() || !r.suffix_tokens.empty() || !r.init_latent.empty()) throw std::runtime_error("a render reference only works on new songs and covers, not when continuing or repainting one");
    }
    if (j.contains("music_tokens") && j["music_tokens"].is_array()) {
        for (auto & v : j["music_tokens"]) r.tokens.push_back(std::clamp(v.get<int>(), 0, 32767));
    }
    r.guidance    = std::clamp(j.value("guidance", 1.0), 0.0, 5.0);
    r.guidance_null   = j.value("guidance_null", r.guidance_null);
    r.guidance_keep   = j.value("guidance_keep", r.guidance_keep);
    r.guidance_exclude = j.value("guidance_exclude", std::string());
    r.guidance_stages = j.value("guidance_stages", r.guidance_stages);
    r.reference_guidance = std::clamp(j.value("reference_guidance", 1.0), 0.0, 6.0);
    r.reference_stages   = j.value("reference_stages", r.reference_stages);
    r.reference_lyrics   = j.value("reference_lyrics", std::string());
    r.reference_hide     = std::clamp(j.value("reference_hide", 0.0), 0.0, 120.0);
    if (j.contains("sampling") && j["sampling"].is_object()) {
        auto defaults = default_sampling();
        for (auto & [stage, values] : j["sampling"].items()) {
            if (!defaults.count(stage) || !values.is_object()) continue;
            StageSampling s = defaults[stage];
            s.temperature   = std::clamp(values.value("temperature", s.temperature), 0.05, 2.0);
            s.top_k         = std::clamp(values.value("top_k", s.top_k), 1, 1000);
            s.top_p         = std::clamp(values.value("top_p", s.top_p), 0.01, 1.0);
            s.penalty       = std::clamp(values.value("penalty", s.penalty), 1.0, 2.0);
            s.window        = std::clamp(values.value("window", s.window), 0, 100);
            r.sampling[stage] = s;
        }
    }
    return r;
}

void run_song(State & st, Job & job, SongRequest req, LoraPick lora, Outside outside = {}) {
    std::vector<std::string> notes;
    // continuing or repainting a real song needs flash's own latents, so those stay on the dit
    if (outside.on && (!req.suffix_tokens.empty() || !req.prefix_tokens.empty() || !req.init_latent.empty())) {
        outside.on = false;
        notes.push_back("this kind of song keeps flash's own renderer, yue2 only renders new songs and covers");
    }
    const bool via_yue2 = outside.on && req.render && !req.plan_only && req.music;
    if (via_yue2 && !req.dit_lora.path.empty()) notes.push_back("yue2 renders this song, so the dit lora sits it out");
    SongCallbacks cb;
    cb.progress  = [&job](const std::string & stage, int done, int total) { job.set_progress(stage, done, total); };
    cb.cancelled = [&job] { return job.cancel.load(); };
    cb.scored    = [&job](const std::string & abc) { job.set_plan(abc); };
    // stream chunks go out in about 4 second pieces so the player can start early
    std::vector<float> buffer;
    const size_t       piece = SAMPLE_RATE * 4;
    cb.audio = [&](const float * pcm, size_t frames) {
        if (!req.stream) return;
        buffer.insert(buffer.end(), pcm, pcm + frames * 2);
        while (buffer.size() / 2 >= piece) {
            job.add_chunk(wav16(buffer.data(), piece), (double) piece / SAMPLE_RATE);
            buffer.erase(buffer.begin(), buffer.begin() + piece * 2);
        }
    };
    try {
        auto started = std::chrono::steady_clock::now();
        std::string err;
        // the dit renders beside the lm only when both fit, otherwise the lm finishes and steps aside first
        // a short wait catches yue2 still wrapping up the last song, it lets go a moment later and the whole song would miss streaming
        const bool both = st.mem.mode == "keep" || (st.mem.mode == "fit" && pair_fits(st, req.render && !via_yue2, 30));
        Phase phase(st.phases, job);
        phase.enter(both);
        cb.lm_finished = [&phase] { phase.written(); };
        req.overlap    = both;
        struct Beside {
            std::atomic<int> & n;
            bool               on;
            ~Beside() {
                if (on) n--;
            }
        } counted{ st.mem.beside, both };
        if (both) st.mem.beside++;
        const bool own = req.render && !req.plan_only && req.music && !via_yue2;
        Beside     ours{ st.mem.own_renders, own };
        if (own) st.mem.own_renders++;
        if (!both) fprintf(stderr, "[flash] %s mode, songs write together and the dit renders them once the language model is done\n", st.mem.mode.c_str());
        // the lm goes first, a dit left from an older setup would push it into system memory
        if (!both && st.lm.loaded() && st.lm.on_gpu() && st.audio.loaded() && st.audio.can_unload()) st.audio.unload();
        if (via_yue2) {
            // yue2 needs the room the dit would take, and its songs never run beside dit songs
            if (st.mem.mode != "keep" && st.audio.loaded() && st.audio.can_unload()) st.audio.unload();
            cb.outside = [&](const std::string & score, const std::function<bool(std::vector<int> &)> & pull, const std::function<void(const float *, size_t)> & audio) {
                // the lm is done by now when it could not share the card
                if (!req.overlap && st.mem.mode != "keep" && st.lm.on_gpu()) st.lm.unload();
                // a decoder on its own card grows to 4 GB and yue2 usually shares that card
                if (st.mem.mode != "keep" && st.mem.own_renders == 0) st.audio.unload_decoder();
                runo::CodecRender r;
                r.tags      = outside.tags.empty() ? req.caption : outside.tags;
                r.lyrics    = outside.lyrics.empty() ? req.lyrics : outside.lyrics;
                r.abc       = score;
                r.model     = outside.model;
                r.vae       = outside.vae;
                r.solver    = outside.solver;
                r.steps     = outside.steps;
                r.ref_tokens  = outside.ref_tokens;
                r.ref_latents = outside.ref_latents;
                r.seed      = req.seed;
                r.pull      = pull;
                r.audio     = audio;
                r.cancelled = [&job] { return job.cancel.load(); };
                auto render = runo::yue2_renderer();
                if (!render) throw std::runtime_error("the yue2 engine stopped before it could render");
                std::string e;
                if (!render(r, &e)) throw std::runtime_error("yue2 render failed: " + e);
            };
        }
        {
            std::lock_guard<std::mutex> lock(st.lora_mu);
            use_lm(st, lora, req.loops);
        }
        struct Seat {
            Lm & lm;
            int  slot;
            ~Seat() { lm.give_slot(slot); }
        } seat{ st.lm, st.lm.take_slot() };
        req.slot = seat.slot;
        SongResult out = st.engine->run(req, cb);
        if (req.stream && !buffer.empty()) job.add_chunk(wav16(buffer.data(), buffer.size() / 2), (double) (buffer.size() / 2) / SAMPLE_RATE);
        double gain = 1.0;
        // the hiss is the flash decoder's, yue2 renders and the streamed preview go out as they are
        if (req.dehiss > 0.0f && !via_yue2 && !out.pcm.empty() && st.audio.has_hissy()) {
            job.set_progress("dehiss", 0, 1);
            st.audio.dehiss(out.pcm, req.dehiss);
        }
        if (req.master && !out.pcm.empty()) {
            job.set_progress("master", 0, 1);
            gain = track_gain(out.pcm);
            soft_clip(out.pcm, (float) gain);
        } else {
            // raw decoder audio, only a plain volume drop when it would clip the file
            float peak = 0;
            for (float v : out.pcm) peak = std::max(peak, std::fabs(v));
            if (peak > 0.999f) {
                gain = 0.999 / peak;
                for (float & v : out.pcm) v *= (float) gain;
            }
        }
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        const size_t frames  = out.pcm.size() / 2;
        json meta = json::object();
        for (auto & [k, v] : out.metadata) meta[k] = v;
        out.warnings.insert(out.warnings.end(), notes.begin(), notes.end());
        json summary = {
            { "seed", req.seed },
            { "plan", out.plan },
            { "abc", out.abc },
            { "metadata", meta },
            { "caption", out.caption_used },
            { "language", out.language },
            { "duration", out.duration_seconds },
            { "audio_seconds", (double) frames / SAMPLE_RATE },
            { "audio_offset", out.audio_offset },
            { "music_tokens", out.music_tokens.size() },
            { "plan_attempts", out.plan_attempts },
            { "warnings", out.warnings },
            { "seconds", seconds },
            { "gain_db", 20 * std::log10(gain) },
            { "precision", st.models.precision },
            { "lora", lora.name },
            { "lora_scale", lora.scale },
            { "loops", req.loops > 0.0f ? req.loops : (float) st.models.loops },
            { "dit_lora", via_yue2 ? "" : std::filesystem::path(req.dit_lora.path).filename().string() },
            { "dit_lora_scale", via_yue2 ? 0.0f : req.dit_lora.scale },
            { "renderer", via_yue2 ? "yue2" : "flash" },
        };
        std::string body;
        body += part("audio", "audio/wav", wav16(out.pcm.data(), frames));
        body += part("result", "application/json", safe_dump(summary, "song result"));
        json codes = out.music_tokens;
        body += part("codes", "application/json", codes.dump());
        if (req.latents) body += part("latent", "application/octet-stream", std::string((const char *) out.latent.data(), out.latent.size() * sizeof(float)));
        body += std::string("--") + BOUNDARY + "--\r\n";
        fprintf(stderr, "[flash] song done: %.1f s of audio in %.1f s\n", (double) frames / SAMPLE_RATE, seconds);
        job.finish(body, std::string("multipart/mixed; boundary=") + BOUNDARY);
    } catch (const std::exception & e) {
        fprintf(stderr, "[flash] song failed: %s\n", e.what());
        job.fail(job.cancel.load() ? "cancelled" : e.what());
    }
}

void run_render(State & st, Job & job, SongRequest req, std::shared_ptr<Feed> feed) {
    SongCallbacks cb;
    cb.progress  = [&job](const std::string & stage, int done, int total) { job.set_progress(stage, done, total); };
    cb.cancelled = [&job] { return job.cancel.load(); };
    // every window's audio goes out as its own chunk, no 4 s batching here
    cb.audio = [&job](const float * pcm, size_t frames) { job.add_chunk(wav16(pcm, frames), (double) frames / SAMPLE_RATE); };
    req.feed = [feed, &job](std::vector<int> & more) {
        std::unique_lock<std::mutex> lock(feed->mu);
        feed->cv.wait_for(lock, std::chrono::milliseconds(200), [&] { return feed->read < feed->tokens.size() || feed->done || job.cancel.load(); });
        if (feed->read < feed->tokens.size()) {
            more.insert(more.end(), feed->tokens.begin() + feed->read, feed->tokens.end());
            feed->read = feed->tokens.size();
            return true;
        }
        // a sender that went quiet for two minutes is treated as finished
        if (!feed->done && std::chrono::steady_clock::now() - feed->touched > std::chrono::seconds(120)) feed->done = true;
        return !feed->done;
    };
    try {
        const auto started = std::chrono::steady_clock::now();
        SongResult out     = st.engine->render_feed(req, cb);
        float      peak    = 0;
        for (float v : out.pcm) peak = std::max(peak, std::fabs(v));
        const double gain = peak > 0.999f ? 0.999 / peak : 1.0;
        if (gain != 1.0)
            for (float & v : out.pcm) v *= (float) gain;
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        const size_t frames  = out.pcm.size() / 2;
        json         meta    = json::object();
        for (auto & [k, v] : out.metadata) meta[k] = v;
        json summary = {
            { "seed", req.seed },         { "plan", out.plan },       { "metadata", meta },
            { "caption", out.caption_used }, { "duration", out.duration_seconds }, { "audio_seconds", (double) frames / SAMPLE_RATE },
            { "music_tokens", out.music_tokens.size() }, { "seconds", seconds }, { "gain_db", 20 * std::log10(gain) },
        };
        std::string body;
        body += part("audio", "audio/wav", wav16(out.pcm.data(), frames));
        body += part("result", "application/json", safe_dump(summary, "render result"));
        body += part("codes", "application/json", json(out.music_tokens).dump());
        if (req.latents) body += part("latent", "application/octet-stream", std::string((const char *) out.latent.data(), out.latent.size() * sizeof(float)));
        body += std::string("--") + BOUNDARY + "--\r\n";
        fprintf(stderr, "[flash] render done: %.1f s of audio in %.1f s\n", (double) frames / SAMPLE_RATE, seconds);
        job.finish(body, std::string("multipart/mixed; boundary=") + BOUNDARY);
    } catch (const std::exception & e) {
        fprintf(stderr, "[flash] render failed: %s\n", e.what());
        job.fail(job.cancel.load() ? "cancelled" : e.what());
    }
    std::lock_guard<std::mutex> lock(st.feeds_mu);
    st.feeds.erase(job.id);
}

void register_routes(runo::Routes & svr, State & st) {
    // render music tokens written elsewhere: body {plan, caption?, lyrics, seed, steps, sampler, first, hop, hold, music_tokens?, done?}, then POST /feed
    svr.Post("/render", [&st](const httplib::Request & req, httplib::Response & res) {
        json body = json::parse(req.body, nullptr, false);
        if (body.is_discarded() || !body.is_object()) return json_error(res, 400, "the request is not json");
        if (!body.contains("plan") || !body["plan"].is_string() || body["plan"].get<std::string>().find("</think>") == std::string::npos)
            return json_error(res, 400, "plan must be the finished plan of the song the tokens come from");
        if (!body.contains("caption")) body["caption"] = "-";
        SongRequest song;
        try {
            song = parse_request(body);
            pick_dit_lora(st, body, song);
        } catch (const std::exception & e) {
            return json_error(res, 400, e.what());
        }
        song.stream_first = body.value("first", 50);
        song.stream_hop   = body.value("hop", 50);
        song.stream_hold  = body.value("hold", song.redo + 16);
        auto feed         = std::make_shared<Feed>();
        feed->tokens      = song.tokens;
        feed->done        = body.value("done", false);
        song.tokens.clear();
        auto job = st.jobs.create("render");
        {
            std::lock_guard<std::mutex> lock(st.feeds_mu);
            st.feeds[job->id] = feed;
        }
        st.jobs.push(job, guarded(st, [&st, song, feed](Job & jb) { run_render(st, jb, song, feed); }, true), "render");
        res.set_content(json({ { "id", job->id } }).dump(), "application/json");
    });
    // body {id, tokens, done?}, tokens are music codes 0 to 32767 in order
    svr.Post("/feed", [&st](const httplib::Request & req, httplib::Response & res) {
        json body = json::parse(req.body, nullptr, false);
        if (body.is_discarded() || !body.is_object()) return json_error(res, 400, "the request is not json");
        std::shared_ptr<Feed> feed;
        {
            std::lock_guard<std::mutex> lock(st.feeds_mu);
            auto it = st.feeds.find(body.value("id", std::string()));
            if (it != st.feeds.end()) feed = it->second;
        }
        if (!feed) return json_error(res, 404, "no render is waiting on that id");
        size_t total = 0;
        {
            std::lock_guard<std::mutex> lock(feed->mu);
            if (feed->done) return json_error(res, 409, "that render was already told it is done");
            if (body.contains("tokens") && body["tokens"].is_array())
                for (auto & v : body["tokens"]) feed->tokens.push_back(std::clamp(v.get<int>(), 0, 32767));
            feed->done    = body.value("done", false);
            feed->touched = std::chrono::steady_clock::now();
            total         = feed->tokens.size();
        }
        feed->cv.notify_all();
        res.set_content(json({ { "ok", true }, { "received", total } }).dump(), "application/json");
    });
    svr.Post("/synth", [&st](const httplib::Request & req, httplib::Response & res) {
        json body;
        try {
            body = json::parse(req.body);
        } catch (...) {
            return json_error(res, 400, "the request is not json");
        }
        SongRequest song;
        LoraPick    lora;
        Outside     outside;
        try {
            song       = parse_request(body);
            song.loops = pick_loops(st, body);
            lora       = pick_lora(st, body);
            pick_dit_lora(st, body, song);
            outside = parse_outside(body);
        } catch (const std::exception & e) {
            return json_error(res, 400, e.what());
        }
        auto job = st.jobs.create("synth");
        // songs with the same loras, loops and renderer run together and share the lm's decodes, low mode keeps them one at a time
        const std::string loras = std::to_string(song.loops) + "|" + lora.path + "|" + std::to_string(lora.scale) + "|" + song.dit_lora.path + "|" + std::to_string(song.dit_lora.scale);
        const std::string group = st.mem.parallel > 1 && st.mem.mode != "low" ? "synth|" + loras + (outside.on ? "|yue2" : "") : "";
        st.jobs.push(job, guarded(st, [&st, song, lora, outside](Job & jb) { run_song(st, jb, song, lora, outside); }, !group.empty()), group);
        res.set_content(json({ { "id", job->id } }).dump(), "application/json");
    });
    // experiments: sample straight from a full prompt, text or music tokens
    svr.Post("/raw", [&st](const httplib::Request & req, httplib::Response & res) {
        json body;
        try {
            body = json::parse(req.body);
        } catch (...) {
            return json_error(res, 400, "the request is not json");
        }
        if (!body.contains("prompt") || !body["prompt"].is_string()) return json_error(res, 400, "prompt is required");
        LoraPick lora;
        try {
            lora = pick_lora(st, body);
        } catch (const std::exception & e) {
            return json_error(res, 400, e.what());
        }
        auto job = st.jobs.create("raw");
        st.jobs.push(job, guarded(st, [&st, body, lora](Job & jb) {
            try {
                use_lm(st, lora, pick_loops(st, body));
                const int first = st.lm.token_id("<|00000|>"), last = st.lm.token_id("<|32767|>");
                const int eos = st.lm.token_id("<|endoftext|>"), end = st.lm.token_id("<|im_end|>");
                const std::string mode = body.value("mode", std::string("text"));
                Recipe r;
                r.seed        = body.value("seed", (uint64_t) 0);
                r.limit       = std::clamp(body.value("max_tokens", 512), 1, 16000);
                r.temperature = std::clamp(body.value("temperature", 0.7), 0.05, 2.0);
                r.top_k       = std::clamp(body.value("top_k", 30), 1, 1000);
                r.top_p       = std::clamp(body.value("top_p", 0.9), 0.01, 1.0);
                r.penalty     = std::clamp(body.value("penalty", 1.0), 1.0, 2.0);
                r.window      = std::clamp(body.value("window", 0), 0, 100);
                if (mode == "music") {
                    r.allow_first = first;
                    r.allow_last  = last;
                } else if (mode == "text") {
                    r.block_first = first;
                    r.block_last  = last;
                }
                r.stops = { eos };
                if (end >= 0 && end != eos) r.stops.push_back(end);
                std::string      text;
                std::vector<int> codes;
                int              produced = 0;
                auto on_token = [&](int token, const std::string & piece) {
                    if (token >= first && token <= last) codes.push_back(token - first);
                    text += piece;
                    if (++produced % 16 == 0) jb.set_progress("raw", produced, r.limit);
                    return true;
                };
                SampleResult out = st.lm.sample(r, st.lm.tokenize(body["prompt"].get<std::string>()), on_token, [&jb] { return jb.cancel.load(); });
                json result = { { "text", text }, { "tokens", produced }, { "codes", codes }, { "stopped", out.end == SampleEnd::Stop } };
                jb.finish(safe_dump(result, "raw result"), "application/json");
            } catch (const std::exception & e) {
                jb.fail(e.what());
            }
        }));
        res.set_content(json({ { "id", job->id } }).dump(), "application/json");
    });
    // codes to plan: body {codes, lyrics?, window?, captions?, seed?}, the job result is the plan flash finds most likely
    svr.Post("/describe", [&st](const httplib::Request & req, httplib::Response & res) {
        json body = json::parse(req.body, nullptr, false);
        if (body.is_discarded() || !body.is_object()) return json_error(res, 400, "the request is not json");
        if (!body.contains("codes") || !body["codes"].is_array() || body["codes"].size() < 50) return json_error(res, 400, "codes must hold at least 50 music tokens");
        DescribeRequest dr;
        LoraPick        lora;
        try {
            for (auto & v : body["codes"]) dr.codes.push_back(v.get<int>());
            dr.lyrics   = body.value("lyrics", std::string());
            dr.window   = std::clamp(body.value("window", 40.0), 4.0, 240.0);
            dr.captions = std::clamp(body.value("captions", 4), 1, 12);
            dr.lean     = std::clamp(body.value("lean", 2.0), 1.0, 5.0);
            dr.seed     = body.value("seed", (uint64_t) 1234);
            dr.user     = body.value("user", std::string("caption"));
            lora        = pick_lora(st, body);
        } catch (const std::exception & e) {
            return json_error(res, 400, e.what());
        }
        auto job = st.jobs.create("describe");
        st.jobs.push(job, guarded(st, [&st, dr, lora](Job & jb) {
            try {
                use_lm(st, lora, 0.0f);
                DescribeResult out = describe(st.lm, dr, [&jb](const std::string & stage, int done, int total) { jb.set_progress(stage, done, total); }, [&jb] { return jb.cancel.load(); });
                json meta  = json::object();
                for (auto & [k, v] : out.metadata) meta[k] = v;
                json tried = json::array();
                for (auto & t : out.tried) tried.push_back({ { "field", t.field }, { "value", t.value }, { "score", t.score } });
                json result = { { "plan", out.plan }, { "metadata", meta }, { "score", out.score }, { "passes", out.passes }, { "seconds", out.seconds }, { "tried", tried } };
                jb.finish(safe_dump(result, "describe result"), "application/json");
            } catch (const std::exception & e) {
                fprintf(stderr, "[describe] failed: %s\n", e.what());
                jb.fail(jb.cancel.load() ? "cancelled" : e.what());
            }
        }));
        res.set_content(json({ { "id", job->id } }).dump(), "application/json");
    });
    // experiments: mean log probability of the codes after each prompt, body {prompts: [...], codes: [...]}
    svr.Post("/score", [&st](const httplib::Request & req, httplib::Response & res) {
        json body = json::parse(req.body, nullptr, false);
        if (body.is_discarded() || !body.contains("prompts") || !body.contains("codes")) return json_error(res, 400, "prompts and codes are required");
        LoraPick lora;
        try {
            lora = pick_lora(st, body);
        } catch (const std::exception & e) {
            return json_error(res, 400, e.what());
        }
        auto job = st.jobs.create("score");
        st.jobs.push(job, guarded(st, [&st, body, lora](Job & jb) {
            try {
                use_lm(st, lora, pick_loops(st, body));
                const int        first = st.lm.token_id("<|00000|>"), last = st.lm.token_id("<|32767|>");
                std::vector<int> codes;
                for (auto & v : body["codes"]) codes.push_back(first + std::clamp(v.get<int>(), 0, 32767));
                json scores = json::array();
                for (auto & p : body["prompts"]) {
                    std::vector<int> ids  = st.lm.tokenize(p.get<std::string>());
                    const size_t     from = ids.size();
                    ids.insert(ids.end(), codes.begin(), codes.end());
                    const std::vector<float> lp = st.lm.score(ids, from, first, last, [&jb] { return jb.cancel.load(); });
                    double sum = 0;
                    for (float v : lp) sum += v;
                    if (body.value("each", false)) scores.push_back(lp);
                    else scores.push_back(lp.empty() ? 0.0 : sum / (double) lp.size());
                }
                jb.finish(json({ { "scores", scores } }).dump(), "application/json");
            } catch (const std::exception & e) {
                jb.fail(e.what());
            }
        }));
        res.set_content(json({ { "id", job->id } }).dump(), "application/json");
    });
    svr.Get("/job", [&st](const httplib::Request & req, httplib::Response & res) {
        auto job = st.jobs.find(req.get_param_value("id"));
        if (!job) return json_error(res, 404, "unknown job");
        if (req.has_param("chunk")) {
            std::string body;
            long        index = std::strtol(req.get_param_value("chunk").c_str(), nullptr, 10);
            if (index < 0 || !job->chunk((size_t) index, body)) return json_error(res, 404, "chunk not ready");
            res.set_content(body, "audio/wav");
            return;
        }
        if (req.get_param_value("result") == "1") {
            if (job->status.load() != JobStatus::Done) return json_error(res, 404, "result not ready");
            res.set_content(job->result_body, job->result_mime);
            return;
        }
        res.set_content(job->status_json(st.jobs.position(job->id)), "application/json");
    });
    svr.Post("/job", [&st](const httplib::Request & req, httplib::Response & res) {
        auto job = st.jobs.find(req.get_param_value("id"));
        if (!job) return json_error(res, 404, "unknown job");
        if (req.get_param_value("cancel") != "1") return json_error(res, 400, "unknown action");
        job->cancel.store(true);
        res.set_content("{\"ok\":true}", "application/json");
    });
    svr.Post("/translate", [&st](const httplib::Request & req, httplib::Response & res) {
        if (!st.audio.has_translator()) return json_error(res, 400, "translator.gguf is not installed");
        if (req.body.empty() || req.body.size() % (64 * sizeof(float))) return json_error(res, 400, "the body must be raw f32 [frames * 64]");
        std::vector<float> yue(req.body.size() / sizeof(float));
        memcpy(yue.data(), req.body.data(), req.body.size());
        std::vector<float> latent = st.audio.translate(yue);
        res.set_content(std::string((const char *) latent.data(), latent.size() * sizeof(float)), "application/octet-stream");
    });
    svr.Post("/encode", [&st](const httplib::Request & req, httplib::Response & res) {
        if (!st.audio.has_encoder()) return json_error(res, 400, "no song encoder is installed, put encoder-ms2.gguf or encoder.gguf in the models folder");
        if (req.body.empty() || req.body.size() % (2 * sizeof(float))) return json_error(res, 400, "the body must be raw f32 interleaved stereo at 48 khz");
        std::vector<float> pcm(req.body.size() / sizeof(float));
        memcpy(pcm.data(), req.body.data(), req.body.size());
        std::vector<float> latent = st.audio.encode(std::move(pcm));
        res.set_content(std::string((const char *) latent.data(), latent.size() * sizeof(float)), "application/octet-stream");
    });
    svr.Post("/dehiss", [&st](const httplib::Request & req, httplib::Response & res) {
        if (!st.audio.has_hissy()) return json_error(res, 400, "hissyfilter.gguf is not installed");
        if (req.body.empty() || req.body.size() % (2 * sizeof(float))) return json_error(res, 400, "the body must be raw f32 interleaved stereo at 48 khz");
        const float        strength = std::clamp((float) std::atof(req.has_param("strength") ? req.get_param_value("strength").c_str() : "1"), 0.0f, 3.0f);
        std::vector<float> pcm(req.body.size() / sizeof(float));
        memcpy(pcm.data(), req.body.data(), req.body.size());
        st.audio.dehiss(pcm, strength);
        res.set_content(std::string((const char *) pcm.data(), pcm.size() * sizeof(float)), "application/octet-stream");
    });
    // body: u32 little endian length, a json header with caption, lyrics and optional spread, then the flash latent as raw f32 [frames * 128]
    svr.Post("/tokenize", [&st](const httplib::Request & req, httplib::Response & res) {
        if (!st.audiotok.available() || !st.audio.has_projector()) return json_error(res, 400, "the audio tokenizer is not installed");
        uint32_t head = 0;
        if (req.body.size() < 4) return json_error(res, 400, "the body is empty");
        memcpy(&head, req.body.data(), 4);
        const size_t rest = req.body.size() - 4;
        if (head > rest || (rest - head) % (LATENT_DIM * sizeof(float)) || rest == head) return json_error(res, 400, "the body must be a json header and a raw f32 latent");
        json meta = json::parse(req.body.substr(4, head), nullptr, false);
        if (meta.is_discarded() || !meta.is_object()) return json_error(res, 400, "the header is not json");
        std::vector<float> latent((rest - head) / sizeof(float));
        memcpy(latent.data(), req.body.data() + 4 + head, rest - head);
        // never beside a render, it may borrow the lm or unload the dit to fit
        std::unique_lock<std::shared_mutex> all(st.mem.job);
        st.mem.last_used = now_seconds();
        std::string err;
        // "clips": [{"frames": n, "lyrics": "..."}] splits the latent into pieces read on one tokenizer load, codes come back joined
        if (meta.contains("clips") && meta["clips"].is_array() && !meta["clips"].empty()) {
            const size_t                  total = latent.size() / LATENT_DIM;
            std::vector<AudioTok::Clip>   clips;
            size_t                        at = 0;
            for (const auto & c : meta["clips"]) {
                const size_t n = c.value("frames", (size_t) 0);
                if (!n || at + n > total) return json_error(res, 400, "the clip frames do not add up to the latent");
                std::vector<float> part(latent.begin() + at * LATENT_DIM, latent.begin() + (at + n) * LATENT_DIM);
                AudioTok::Clip     clip;
                clip.rows   = st.audio.project(part, &clip.slot);
                clip.lyrics = c.value("lyrics", meta.value("lyrics", ""));
                clips.push_back(std::move(clip));
                at += n;
            }
            if (at != total) return json_error(res, 400, "the clip frames do not add up to the latent");
            const auto pieces = st.audiotok.run_clips(clips, meta.value("caption", ""), &err, std::clamp(meta.value("spread", DEFAULT_SPREAD), 0, 500));
            if (pieces.empty()) return json_error(res, 500, err.empty() ? "the audio tokenizer failed" : err);
            std::vector<int> codes;
            json             sizes = json::array();
            for (const auto & p : pieces) {
                codes.insert(codes.end(), p.begin(), p.end());
                sizes.push_back(p.size());
            }
            res.set_content(json{ { "codes", codes }, { "frames", codes.size() }, { "clips", sizes } }.dump(), "application/json");
            return;
        }
        std::vector<float>       slot;
        const std::vector<float> rows = st.audio.project(latent, &slot);
        const std::vector<int>   codes = st.audiotok.run(rows, slot, meta.value("caption", ""), meta.value("lyrics", ""), &err, std::clamp(meta.value("spread", DEFAULT_SPREAD), 0, 500));
        if (codes.empty()) return json_error(res, 500, err.empty() ? "the audio tokenizer failed" : err);
        res.set_content(json{ { "codes", codes }, { "frames", codes.size() } }.dump(), "application/json");
    });
    svr.Get("/health", [](const httplib::Request &, httplib::Response & res) { res.set_content("{\"status\":\"ok\"}", "application/json"); });
    // frees the lm, dit and decoder now unless a job is using them, the next song loads them again
    svr.Post("/unload", [&st](const httplib::Request &, httplib::Response & res) {
        const size_t freed = release_idle(st);
        res.set_content(json({ { "freed_mb", freed >> 20 }, { "lm_loaded", st.lm.loaded() }, { "dit_loaded", st.audio.loaded() } }).dump(), "application/json");
    });
    svr.Get("/props", [&st](const httplib::Request &, httplib::Response & res) {
        json loras = json::array();
        std::error_code ec;
        if (!st.loras.empty()) {
            for (auto & e : std::filesystem::directory_iterator(st.loras, ec)) {
                const auto ext = e.path().extension().string();
                const bool folder = e.is_directory() && std::filesystem::is_regular_file(e.path() / "adapter_model.safetensors");
                if (folder || (e.is_regular_file() && (ext == ".safetensors" || ext == ".gguf"))) loras.push_back(e.path().filename().string());
            }
        }
        json j = {
            { "loras", loras },
            { "lora_runtime", !st.loras.empty() },
            { "dit_lora", !st.loras.empty() },
            { "version", st.version },
            { "model", "ace-music-v1-flash" },
            { "device", st.audio.device() },
            { "decoder_device", st.audio.decoder_device() },
            { "guidance", st.lm.guide_lanes() > 0 },
            { "guide_lanes", st.lm.guide_lanes() },
            { "precision", st.models.precision },
            { "drafter", st.lm.has_drafter() },
            { "translator", st.audio.has_translator() },
            { "encoder", st.audio.has_encoder() },
            { "encoder_name", st.audio.encoder_name() },
            { "dehiss", st.audio.has_hissy() },
            { "audiotok", st.audiotok.available() && st.audio.has_projector() },
            { "audiotok_version", st.audiotok.version() },
            { "loops", st.models.loops },
            { "max_loops", st.models.max_loops },
            { "max_batch", 1 },
            { "parallel", st.mem.mode == "low" ? 1 : st.mem.parallel },
            { "yue2_renderer", (bool) runo::yue2_renderer() },
            { "render_reference", true },
            { "samplers", json::array({ "ab3", "midpoint", "er_sde", "euler", "euler16", "euler50" }) },
            { "pending", st.jobs.pending() },
            { "memory", st.mem.mode },
            { "idle_unload", st.mem.idle },
            { "lm_loaded", st.lm.loaded() },
            { "dit_loaded", st.audio.loaded() },
        };
        res.set_content(j.dump(), "application/json");
    });
}

std::string arg(int argc, char ** argv, const char * name, const std::string & fallback = "") {
    for (int i = 1; i + 1 < argc; i++) {
        if (!strcmp(argv[i], name)) return argv[i + 1];
    }
    return fallback;
}

bool flag(int argc, char ** argv, const char * name) {
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], name)) return true;
    }
    return false;
}

std::unique_ptr<State> g_state;

}  // namespace

namespace flash::server {

int start(int argc, char ** argv, runo::Routes & svr) {
    if (flag(argc, argv, "--help") || arg(argc, argv, "--models").empty()) {
        fprintf(stderr,
                "flash-server: ACE Music v1 Flash over HTTP\n\n"
                "Usage: flash-server --models <gguf dir> [--bits 16|8|4] [--lm <file in the dir>] [--loras <dir>] [--loop-depth 1|2|3] [--no-drafter] [--no-lora-blend] [--lm-gpu-layers 999] [--audiotok-gpu-layers 999] [--audiotok-keep] [--context 24576] [--memory keep|fit|low] [--idle-unload <sec>] [--prewarm] [--parallel 2] [--device CUDA0] [--helper-device CUDA1] [--decoder-device CUDA1] [--host 127.0.0.1] [--port 8095]\n\n"
                "Based on ACE Music v1 Flash, https://acemusic.ai\n");
        return flag(argc, argv, "--help") ? 0 : 1;
    }
    std::filesystem::path dir = arg(argc, argv, "--models");
    g_state                   = std::make_unique<State>();
    State &           st      = *g_state;
    const std::string lm_file = arg(argc, argv, "--lm");
    st.models.lm      = !lm_file.empty() && std::filesystem::exists(dir / lm_file) ? (dir / lm_file).string() : pick_lm(dir, arg(argc, argv, "--bits"));
    st.loras          = arg(argc, argv, "--loras");
    st.models.dit     = (dir / "dit.gguf").string();
    st.models.decoder = (dir / "decoder.gguf").string();
    if (!flag(argc, argv, "--no-drafter")) {
        for (const char * name : { "drafter-Q8_0.gguf", "drafter.gguf" }) {
            if (std::filesystem::exists(dir / name)) {
                st.models.drafter = (dir / name).string();
                break;
            }
        }
    }
    if (st.models.lm.empty() || !std::filesystem::exists(st.models.dit) || !std::filesystem::exists(st.models.decoder)) {
        fprintf(stderr, "flash-server: %s needs lm.gguf (or a quantized one), dit.gguf and decoder.gguf\n", dir.string().c_str());
        return 1;
    }
    const std::string depth = arg(argc, argv, "--loop-depth", "2");
    if (depth != "1" && depth != "2" && depth != "3") {
        fprintf(stderr, "flash-server: --loop-depth must be 1, 2 or 3\n");
        return 1;
    }
    st.models.loops = std::atoi(depth.c_str());
    if (gguf_context * meta = gguf_init_from_file(st.models.lm.c_str(), { true, nullptr })) {
        const auto key = gguf_find_key(meta, "qwen35.loop.depth");
        if (key >= 0) st.models.max_loops = (int) gguf_get_val_u32(meta, key);
        gguf_free(meta);
    }
    // the patched llama reads this at load for the lm and the drafter taps
#ifdef _WIN32
    _putenv_s("ACEMUSIC_LOOP_DEPTH", depth.c_str());
#else
    setenv("ACEMUSIC_LOOP_DEPTH", depth.c_str(), 1);
#endif
    std::string err;
    LmOptions   lo;
    lo.model   = st.models.lm;
    lo.drafter = st.models.drafter;
    // --helper-device puts the dit, decoder and encoders on a second card, the lm stays on --device
    const std::string main_dev  = arg(argc, argv, "--device");
    const std::string lm_dev    = arg(argc, argv, "--lm-device", main_dev);
    const std::string audio_dev = arg(argc, argv, "--helper-device", main_dev);
    lo.device                   = lm_dev;
    if (lo.device == "CPU" || lo.device == "cpu") lo.device.clear();
    lo.threads = std::atoi(arg(argc, argv, "--threads", "-1").c_str());
    lo.blend   = !flag(argc, argv, "--no-lora-blend");
    lo.batch   = std::atoi(arg(argc, argv, "--batch", "512").c_str());
    // 0 keeps the lm in system ram so a small card only holds the dit and decoder
    lo.gpu_layers = std::atoi(arg(argc, argv, "--lm-gpu-layers", "999").c_str());
    lo.context    = std::max(2048, std::atoi(arg(argc, argv, "--context", "24576").c_str()));
    st.mem.mode   = arg(argc, argv, "--memory", flag(argc, argv, "--keep-loaded") ? "keep" : "fit");
    if (st.mem.mode != "keep" && st.mem.mode != "fit" && st.mem.mode != "low") {
        fprintf(stderr, "flash-server: --memory must be keep, fit or low\n");
        return 1;
    }
    st.mem.idle   = std::max(0, std::atoi(arg(argc, argv, "--idle-unload", "0").c_str()));
    st.mem.device       = lm_dev;
    st.mem.audio_device = audio_dev;
    st.mem.split        = !lm_dev.empty() && !audio_dev.empty() && lm_dev != audio_dev;
    if (st.mem.split) fprintf(stderr, "[flash] language model on %s, dit and decoder on %s\n", lm_dev.c_str(), audio_dev.c_str());
    st.mem.parallel = std::clamp(std::atoi(arg(argc, argv, "--parallel", "2").c_str()), 1, 8);
    lo.slots        = st.mem.mode == "low" ? 1 : st.mem.parallel;
    st.jobs.set_parallel(lo.slots);
    if (!st.lm.load(lo, &err)) {
        fprintf(stderr, "flash-server: %s\n", err.c_str());
        return 1;
    }
    st.models.precision = std::filesystem::path(st.models.lm).stem().string();
    if (!st.audio.configure(st.models.dit, st.models.decoder, audio_dev, &err, arg(argc, argv, "--decoder-device"))) {
        fprintf(stderr, "flash-server: %s\n", err.c_str());
        return 1;
    }
    st.lm.before_load    = [&st](size_t need) { make_room(st, true, need); };
    st.audio.before_load = [&st](size_t need) { make_room(st, false, need); };
    st.mem.decoder_device   = arg(argc, argv, "--decoder-device");
    st.audio.before_decoder = [&st](size_t need) { make_room_decoder(st, need); };
    // the backend can only be split once, so that setup loads up front and the dit stays, the decoder comes and goes
    const bool prewarm = flag(argc, argv, "--prewarm") || !arg(argc, argv, "--decoder-device").empty();
    if (prewarm) {
        std::unique_lock<std::shared_mutex> lock(st.mem.job);
        if (!st.lm.ensure(&err)) {
            fprintf(stderr, "flash-server: %s\n", err.c_str());
            return 1;
        }
        // low mode only warms the lm, the first song needs it first
        if (st.mem.mode != "low" && (st.mem.mode == "keep" || !arg(argc, argv, "--decoder-device").empty() || pair_fits(st))) {
            if (!st.audio.ensure(&err)) {
                fprintf(stderr, "flash-server: %s\n", err.c_str());
                return 1;
            }
        }
    }
    st.mem.last_used = now_seconds();
    runo::memory_register("flash", [&st] { return release_idle(st); }, [&st] {
        std::unique_lock<std::shared_mutex> lock(st.mem.job, std::try_to_lock);
        return !lock.owns_lock();
    });
    if (st.mem.idle > 0) {
        st.mem.idler = std::thread([&st] {
            while (!st.mem.quit) {
                std::this_thread::sleep_for(std::chrono::seconds(2));
                if ((st.lm.loaded() || st.audio.loaded()) && now_seconds() - st.mem.last_used >= st.mem.idle && release_idle(st))
                    fprintf(stderr, "[flash] idle for %d s, models unloaded\n", st.mem.idle);
            }
        });
    }
    if (std::filesystem::exists(dir / "translator.gguf") && !st.audio.load_translator((dir / "translator.gguf").string())) {
        fprintf(stderr, "flash-server: translator.gguf could not be loaded, continuing without it\n");
    }
    const bool ms2 = std::filesystem::exists(dir / "encoder-ms2.gguf") && st.audio.load_ms2((dir / "encoder-ms2.gguf").string());
    if (!ms2 && std::filesystem::exists(dir / "encoder-ms2.gguf")) fprintf(stderr, "flash-server: encoder-ms2.gguf could not be loaded, trying encoder.gguf\n");
    // ms2 is the primary encoder, the older v2 only loads when ms2 is missing
    if (!ms2 && std::filesystem::exists(dir / "encoder.gguf") && !st.audio.load_encoder((dir / "encoder.gguf").string())) {
        fprintf(stderr, "flash-server: encoder.gguf could not be loaded, continuing without it\n");
    }
    if (std::filesystem::exists(dir / "hissyfilter.gguf") && !st.audio.load_hissy((dir / "hissyfilter.gguf").string())) {
        fprintf(stderr, "flash-server: hissyfilter.gguf could not be loaded, continuing without it\n");
    }
    // a 4 bit main lm reads the tokenizer lora badly (65 to 82% of tokens vs 94% at 8 bit), so it takes a merged copy when one is there
    const bool small = st.models.precision.find("Q4") != std::string::npos;
    const auto file_8 = dir / "lm-audiotok-Q8_0.gguf", file_16 = dir / "lm-audiotok.gguf";
    const std::string tok_file = std::filesystem::exists(file_8) && (small || !std::filesystem::exists(file_16)) ? file_8.string()
                               : std::filesystem::exists(file_16)                                                 ? file_16.string()
                                                                                                                  : "";
    const bool tok_lora = std::filesystem::exists(dir / "audiotok-lora.safetensors") && (!small || tok_file.empty()) && !flag(argc, argv, "--audiotok-file");
    if ((tok_lora || !tok_file.empty()) && std::filesystem::exists(dir / "audiotok-proj.gguf")) {
        const int layers = std::atoi(arg(argc, argv, "--audiotok-gpu-layers", "999").c_str());
        if (st.audio.load_projector((dir / "audiotok-proj.gguf").string())) {
            st.audiotok.configure(tok_file, layers, lo.threads, flag(argc, argv, "--audiotok-keep"), lo.device);
            if (tok_lora) st.audiotok.share(&st.lm, (dir / "audiotok-lora.safetensors").string(), st.models.loops);
            st.audiotok.before_load = [&st](size_t need, bool keep_lm) { make_room_audiotok(st, need, keep_lm); };
            fprintf(stderr, "flash-server: audio tokenizer from the %s\n", st.audiotok.mode() == "lora" ? "lora on the main language model" : tok_file.c_str());
        } else fprintf(stderr, "flash-server: audiotok-proj.gguf could not be loaded, continuing without the audio tokenizer\n");
    }
    try {
        st.engine = std::make_unique<Engine>(st.lm, st.audio);
    } catch (const std::exception & e) {
        fprintf(stderr, "flash-server: %s\n", e.what());
        return 1;
    }
    register_routes(svr, st);
    runo::jobs_register("flash", [&st](const std::string & id) {
        auto job = st.jobs.find(id);
        return job ? job->status_json(st.jobs.position(id)) : std::string();
    });
    fprintf(stderr, "flash-server %s ready, lm %s (%s)%s, dit on %s, decoder on %s. Based on ACE Music v1 Flash, https://acemusic.ai\n", st.version.c_str(),
            st.models.lm.c_str(), st.models.precision.c_str(), st.models.drafter.empty() ? "" : " with drafter", st.audio.device().c_str(), st.audio.decoder_device().c_str());
    return 0;
}

void stop() {
    if (!g_state) return;
    runo::jobs_unregister("flash");
    runo::memory_unregister("flash");
    g_state->mem.quit = true;
    if (g_state->mem.idler.joinable()) g_state->mem.idler.join();
    g_state->jobs.stop();
    g_state.reset();
}

}  // namespace flash::server
