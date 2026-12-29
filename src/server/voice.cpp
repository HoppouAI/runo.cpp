#include "voice.h"

#include "memory.h"

#include "../engines/hsvc/convert.h"
#include "../engines/rvc/convert.h"

#include <nlohmann/json.hpp>

#include <atomic>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <memory>
#include <mutex>

using json   = nlohmann::json;
namespace fs = std::filesystem;

namespace runo::voice {
namespace {

struct Loaded {
    std::unique_ptr<hsvc::Device>  device;
    std::unique_ptr<hsvc::Shared>  shared;
    std::unique_ptr<hsvc::Voice>   voice;
    std::unique_ptr<rvc::Listener> ears;
    std::unique_ptr<rvc::Voice>    rvc;
    std::string                    file, base, pitch, where;

    size_t bytes() const {
        return (shared ? shared->bytes() : 0) + (voice ? voice->w.bytes() : 0) + (ears ? ears->bytes() : 0) + (rvc ? rvc->bytes() : 0);
    }

    void drop() {
        voice.reset();
        shared.reset();
        rvc.reset();
        ears.reset();
        device.reset();
        file.clear();
        base.clear();
        pitch.clear();
        where.clear();
    }
};

struct Entry {
    fs::path                 path;
    std::string              id, name;
    std::vector<std::string> speakers;
    bool                     indexed = false;
    int                      epoch = 0, step = 0;
    bool                     rvc = false;
    std::string              embedder;
};

struct Library {
    fs::path           shared;
    std::vector<Entry> voices;
};

struct Now {
    bool        busy = false;
    std::string voice, stage;
    double      done = 0;
};

std::mutex        g_mu;  // held for a whole conversion
std::mutex        g_info;
std::string       g_dir, g_device;
Now               g_now;
std::atomic<bool> g_loaded{ false };
Loaded            g_model;

// these sit next to the shared model
fs::path beside(const fs::path & shared, const char * name) {
    std::error_code ec;
    const fs::path  p = shared.parent_path() / name;
    return !shared.empty() && fs::is_regular_file(p, ec) ? p : fs::path();
}

fs::path pitch_file(const fs::path & shared) { return beside(shared, "hsvc-rmvpe.gguf"); }

// rvc voices bring their own idea of what to listen with
fs::path content_file(const Entry & voice, const fs::path & shared) {
    if (voice.embedder == "spin-v2") return shared;
    return voice.embedder == "contentvec" ? beside(shared, "rvc-contentvec.gguf") : fs::path();
}

std::string utf8(const fs::path & p) {
    const auto s = p.u8string();
    return std::string(s.begin(), s.end());
}

Entry read_voice(const fs::path & path) {
    if (rvc::is_voice(utf8(path))) {
        const rvc::Info i = rvc::read_info(utf8(path));
        Entry           e{ path, utf8(path.stem()), i.name, {}, i.indexed, i.epoch, i.step, true, i.embedder };
        for (int k = 0; k < std::min(i.speakers, 256); k++) e.speakers.push_back(std::to_string(k));
        return e;
    }
    hsvc::Weights head(utf8(path), "hsvc-voice", nullptr);
    return { path, utf8(path.stem()), head.text("hsvc.name"), head.texts("hsvc.speakers"), head.has("index.bank"), head.u32("hsvc.epoch"), head.u32("hsvc.step") };
}

// the kind of model a gguf holds is in its header, anything else in the folder is skipped
Library scan() {
    std::string dir;
    {
        std::lock_guard<std::mutex> lock(g_info);
        dir = g_dir;
    }
    Library         out;
    std::error_code ec;
    if (dir.empty()) return out;
    for (const auto & f : fs::directory_iterator(fs::u8path(dir), ec)) {
        if (f.path().extension() != ".gguf") continue;
        try {
            out.voices.push_back(read_voice(f.path()));
            continue;
        } catch (const std::exception &) {
        }
        try {
            hsvc::Weights head(utf8(f.path()), "hsvc-shared", nullptr);
            out.shared = f.path();
        } catch (const std::exception &) {
        }
    }
    std::sort(out.voices.begin(), out.voices.end(), [](const Entry & a, const Entry & b) { return a.id < b.id; });
    return out;
}

void reply(httplib::Response & res, int status, const json & body) {
    res.status = status;
    res.set_content(body.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
}

json status() {
    const Library lib = scan();
    json          list = json::array();
    for (const Entry & v : lib.voices)
        list.push_back({ { "id", v.id }, { "name", v.name }, { "kind", v.rvc ? "rvc" : "hsvc" }, { "speakers", v.speakers }, { "indexed", v.indexed }, { "epoch", v.epoch }, { "step", v.step } });
    std::lock_guard<std::mutex> lock(g_info);
    json r = { { "available", !lib.shared.empty() && !lib.voices.empty() }, { "shared", !lib.shared.empty() }, { "pitch", pitch_file(lib.shared).empty() ? "hspe" : "rmvpe" }, { "rvc", !beside(lib.shared, "rvc-contentvec.gguf").empty() && !pitch_file(lib.shared).empty() }, { "loaded", g_loaded.load() }, { "models", g_dir }, { "voices", list }, { "busy", g_now.busy } };
    if (g_now.busy) r["job"] = { { "voice", g_now.voice }, { "stage", g_now.stage }, { "progress", g_now.done } };
    return r;
}

std::vector<float> mono(const std::string & raw, int channels) {
    std::vector<float> all(raw.size() / sizeof(float)), out(all.size() / channels);
    if (!all.empty()) memcpy(all.data(), raw.data(), all.size() * sizeof(float));
    for (size_t i = 0; i < out.size(); i++) {
        float sum = 0;
        for (int c = 0; c < channels; c++) sum += all[i * channels + c];
        out[i] = std::isfinite(sum) ? sum / (float) channels : 0.0f;
    }
    return out;
}

// 24 bit mono at 48 kHz
std::string wav_file(const std::vector<float> & x) {
    std::string out = "RIFF";
    auto        num = [&](uint32_t v, int bytes) {
        for (int i = 0; i < bytes; i++) out += (char) (v >> (8 * i));
    };
    const uint32_t size = (uint32_t) x.size() * 3;
    num(36 + size, 4);
    out += "WAVEfmt ";
    num(16, 4);
    num(1, 2);
    num(1, 2);
    num(48000, 4);
    num(48000 * 3, 4);
    num(3, 2);
    num(24, 2);
    out += "data";
    num(size, 4);
    out.reserve(out.size() + size);
    for (float v : x) num((uint32_t) (int32_t) std::lround(std::clamp(v, -1.0f, 1.0f) * 8388607.0f), 3);
    return out;
}

void load(const Library & lib, const Entry & pick, const fs::path & better, const std::string & where) {
    const fs::path    ground = pick.rvc ? content_file(pick, lib.shared) : lib.shared;
    const std::string file = utf8(pick.path), base = (pick.rvc ? "rvc " : "") + utf8(ground), pitch = utf8(better);
    if (g_model.where != where || g_model.base != base || g_model.pitch != pitch) g_model.drop();
    if (!g_model.device) g_model.device = std::make_unique<hsvc::Device>(where);
    g_model.where = where;
    g_model.base  = base;
    g_model.pitch = pitch;
    if (g_model.file == file) return;
    std::error_code ec;
    const bool      ready = g_model.shared || g_model.ears;
    const size_t    need = (ready ? 0 : (size_t) fs::file_size(ground, ec) + (better.empty() ? 0 : (size_t) fs::file_size(better, ec))) + (size_t) fs::file_size(pick.path, ec);
    g_model.voice.reset();
    g_model.rvc.reset();
    g_model.file.clear();
    if (where != "CPU") runo::memory_make_room("voice", need + ((size_t) 1024 << 20), where);
    if (pick.rvc) {
        if (!g_model.ears) g_model.ears = std::make_unique<rvc::Listener>(utf8(ground), pick.embedder == "spin-v2", pitch, *g_model.device);
        g_model.rvc = std::make_unique<rvc::Voice>(file, *g_model.device);
    } else {
        if (!g_model.shared) g_model.shared = std::make_unique<hsvc::Shared>(base, pitch, *g_model.device);
        g_model.voice = std::make_unique<hsvc::Voice>(file, *g_model.device);
    }
    g_model.file  = file;
    g_loaded      = true;
    fprintf(stderr, "[voice] loaded %s on %s with %s pitch (%.0f MB)\n", pick.id.c_str(), ggml_backend_name(g_model.device->gpu), pitch.empty() ? "hspe" : "rmvpe", (double) g_model.bytes() / 1048576.0);
}

void unload() {
    if (g_model.device) fprintf(stderr, "[voice] unloaded the voice models\n");
    g_model.drop();
    g_loaded = false;
}

void convert(const httplib::Request & req, httplib::Response & res) {
    if (!req.form.has_file("audio") || !(req.form.has_file("request") || req.form.has_field("request"))) {
        reply(res, 400, { { "error", "send audio and request as multipart parts" } });
        return;
    }
    const json body = json::parse(req.form.has_file("request") ? req.form.get_file("request").content : req.form.get_field("request"), nullptr, false);
    if (!body.is_object()) {
        reply(res, 400, { { "error", "request has to be a json object" } });
        return;
    }
    hsvc::Options opt;
    rvc::Options  own;
    std::string   want, format, file, shared, where, pitch;
    int           rate = 0, channels = 0;
    bool          keep = false;
    try {
        want        = body.value("voice", "");
        file        = body.value("file", "");
        shared      = body.value("shared", "");
        where       = body.value("device", g_device);
        pitch       = body.value("pitch_model", "");
        format      = body.value("format", "wav");
        rate        = body.value("rate", 48000);
        channels    = body.value("channels", 1);
        keep        = body.value("keep", false);
        opt.speaker = body.value("speaker", 0);
        opt.pitch   = std::clamp(body.value("pitch", 0.0f), -36.0f, 36.0f);
        opt.breath  = std::clamp(body.value("breath", 1.0f), 0.0f, 2.0f);
        opt.index   = std::clamp(body.value("index", 0.0f), 0.0f, 1.0f);
        opt.seed    = body.value("seed", (uint64_t) 0);
        own.speaker  = opt.speaker;
        own.pitch    = opt.pitch;
        own.seed     = opt.seed;
        own.index    = std::clamp(body.value("index", 0.75f), 0.0f, 1.0f);
        own.protect  = std::clamp(body.value("protect", 0.33f), 0.0f, 0.5f);
        own.loudness = std::clamp(body.value("loudness", 0.0f), 0.0f, 1.0f);
    } catch (const json::exception &) {
        reply(res, 400, { { "error", "a setting in the request has the wrong type" } });
        return;
    }
    if (rate < 8000 || rate > 192000 || channels < 1 || channels > 2 || (format != "wav" && format != "f32")) {
        reply(res, 400, { { "error", "rate has to be 8000 to 192000, channels 1 or 2 and format wav or f32" } });
        return;
    }
    if (!pitch.empty() && pitch != "hspe" && pitch != "rmvpe") {
        reply(res, 400, { { "error", "pitch_model has to be rmvpe or hspe" } });
        return;
    }
    Library         lib = file.empty() || shared.empty() ? scan() : Library{};
    std::error_code ec;
    if (!shared.empty()) lib.shared = fs::is_regular_file(fs::u8path(shared), ec) ? fs::u8path(shared) : fs::path();
    if (!file.empty()) {
        lib.voices.clear();
        try {
            lib.voices.push_back(read_voice(fs::u8path(file)));
        } catch (const std::exception &) {
        }
        want.clear();
    }
    const auto pick = std::find_if(lib.voices.begin(), lib.voices.end(), [&](const Entry & v) { return v.id == want || (want.empty() && lib.voices.size() == 1); });
    if (lib.shared.empty() || pick == lib.voices.end()) {
        reply(res, 404, { { "error", lib.shared.empty() ? "the voice models are not installed" : "no voice called " + want } });
        return;
    }
    const fs::path better = pitch == "hspe" ? fs::path() : pitch_file(lib.shared);
    if (pitch == "rmvpe" && better.empty()) {
        reply(res, 404, { { "error", "hsvc-rmvpe.gguf is not next to hsvc-shared.gguf" } });
        return;
    }
    if (pick->rvc && (better.empty() || content_file(*pick, lib.shared).empty())) {
        const bool known = pick->embedder == "contentvec" || pick->embedder == "spin-v2";
        reply(res, known ? 404 : 422, { { "error", known ? "the models for rvc voices are not installed" : "this voice was trained with the " + pick->embedder + " content model, only contentvec and spin-v2 work" } });
        return;
    }
    if (opt.speaker < 0 || opt.speaker >= (int) std::max<size_t>(1, pick->speakers.size())) {
        reply(res, 400, { { "error", "that voice has no such speaker" } });
        return;
    }
    std::vector<float> pcm = mono(req.form.get_file("audio").content, channels);
    if (pcm.size() < (size_t) rate / 10) {
        reply(res, 400, { { "error", "the audio is too short" } });
        return;
    }
    std::lock_guard<std::mutex> lock(g_mu);
    const auto                  tell = [&](const char * stage, double done) {
        std::lock_guard<std::mutex> info(g_info);
        g_now = { true, pick->id, stage, done };
    };
    opt.progress  = tell;
    opt.cancelled = [&] { return req.is_connection_closed && req.is_connection_closed(); };
    own.progress  = opt.progress;
    own.cancelled = opt.cancelled;
    try {
        const auto   t0      = std::chrono::steady_clock::now();
        const double seconds = (double) pcm.size() / rate;
        tell("loading", 0);
        load(lib, *pick, better, where.empty() ? "CPU" : where);
        const std::vector<float> out  = pick->rvc ? g_model.rvc->convert(*g_model.device, *g_model.ears, pcm, rate, own) : hsvc::convert(*g_model.device, *g_model.shared, *g_model.voice, std::move(pcm), rate, opt);
        const double             took = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        fprintf(stderr, "[voice] %.0f s of audio as %s in %.2f s\n", seconds, pick->id.c_str(), took);
        res.set_header("X-Sample-Rate", "48000");
        if (format == "f32") res.set_content(std::string((const char *) out.data(), out.size() * sizeof(float)), "application/octet-stream");
        else res.set_content(wav_file(out), "audio/wav");
    } catch (const hsvc::Cancelled &) {
        fprintf(stderr, "[voice] the caller left, stopped\n");
        reply(res, 499, { { "error", "cancelled" } });
    } catch (const rvc::Cancelled &) {
        fprintf(stderr, "[voice] the caller left, stopped\n");
        reply(res, 499, { { "error", "cancelled" } });
    } catch (const std::exception & ex) {
        fprintf(stderr, "[voice] failed: %s\n", ex.what());
        keep = false;
        reply(res, 500, { { "error", ex.what() } });
    }
    if (!keep) unload();
    std::lock_guard<std::mutex> info(g_info);
    g_now = {};
}

}  // namespace

void configure(const std::string & models_dir, const std::string & device) {
    g_dir    = models_dir;
    g_device = device;
    runo::memory_register("voice", [] { return release(); });
}

size_t release() {
    std::unique_lock<std::mutex> lock(g_mu, std::try_to_lock);
    if (!lock.owns_lock() || !g_model.device) return 0;
    const size_t bytes = g_model.bytes();
    unload();
    return bytes;
}

void add_routes(httplib::Server & svr) {
    svr.Get("/voice/status", [](const httplib::Request &, httplib::Response & res) { reply(res, 200, status()); });
    // {"path": "..."} is the folder with the shared model and the voices
    svr.Post("/voice/models", [](const httplib::Request & req, httplib::Response & res) {
        const json body = json::parse(req.body, nullptr, false);
        if (!body.is_object() || !body.contains("path") || !body["path"].is_string()) {
            reply(res, 400, { { "error", "send {\"path\": ...}" } });
            return;
        }
        {
            std::lock_guard<std::mutex> lock(g_info);
            g_dir = body["path"].get<std::string>();
        }
        reply(res, 200, status());
    });
    // multipart: audio is raw f32 pcm, request is {"voice" or "file" plus "shared", "device", "rate", "channels", "pitch", "index", "breath", "speaker", "seed", "pitch_model", "format", "keep"}, rvc voices take "protect" and "loudness" too
    svr.Post("/voice/convert", convert);
}

}  // namespace runo::voice
