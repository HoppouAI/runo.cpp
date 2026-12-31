#include "midi.h"

#include "memory.h"

// windows.h leaves these behind
#undef near
#undef far
#undef small

#include "../engines/midi/transcribe.h"

#include <nlohmann/json.hpp>

#include <atomic>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <memory>
#include <mutex>

using json   = nlohmann::json;
namespace fs = std::filesystem;

namespace runo::notes {
namespace {

constexpr double kLongest = 20 * 60;

struct Cancelled {};

std::mutex                         g_mu;  // held while a recording is being worked on
std::mutex                         g_info;
std::string                        g_dir, g_device;
std::atomic<bool>                  g_loaded{ false }, g_busy{ false };
std::atomic<double>                g_done{ 0 };
std::unique_ptr<midi::Transcriber> g_model;
std::string                        g_file, g_where;

std::string utf8(const fs::path & p) {
    const auto s = p.u8string();
    return std::string(s.begin(), s.end());
}

bool is_model(const fs::path & p) {
    try {
        hsvc::Weights head(utf8(p), "runo-dettato", nullptr);
        return true;
    } catch (const std::exception &) {
        return false;
    }
}

std::string find() {
    std::string dir;
    {
        std::lock_guard<std::mutex> lock(g_info);
        dir = g_dir;
    }
    std::error_code ec;
    if (dir.empty()) return "";
    for (const auto & f : fs::directory_iterator(fs::u8path(dir), ec))
        if (f.path().extension() == ".gguf" && is_model(f.path())) return utf8(f.path());
    return "";
}

void reply(httplib::Response & res, int status, const json & body) {
    res.status = status;
    res.set_content(body.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
}

json status() {
    json r = { { "available", !find().empty() }, { "loaded", g_loaded.load() }, { "busy", g_busy.load() } };
    if (g_busy) r["progress"] = g_done.load();
    return r;
}

void unload() {
    if (g_model) fprintf(stderr, "[notes] unloaded the note models\n");
    g_model.reset();
    g_loaded = false;
}

void load(const std::string & file, const std::string & where, midi::Mode mode, double seconds) {
    if (g_model && (g_file != file || g_where != where)) unload();
    if (where != "CPU") runo::memory_make_room("notes", midi::Transcriber::wants(mode, seconds), where);
    if (g_model) return;
    g_model  = std::make_unique<midi::Transcriber>(file, where);
    g_file   = file;
    g_where  = where;
    g_loaded = true;
    fprintf(stderr, "[notes] loaded the note models on %s\n", g_model->device());
}

std::vector<float> mono(const std::string & raw, int channels) {
    std::vector<float> out(raw.size() / sizeof(float) / channels);
    for (size_t i = 0; i < out.size(); i++) {
        float sum = 0, v = 0;
        for (int c = 0; c < channels; c++) {
            memcpy(&v, raw.data() + (i * channels + c) * sizeof(float), sizeof(float));
            sum += v;
        }
        out[i] = std::isfinite(sum) ? sum / (float) channels : 0.0f;
    }
    return out;
}

void transcribe(const httplib::Request & req, httplib::Response & res) {
    if (!req.form.has_file("audio") || !(req.form.has_file("request") || req.form.has_field("request"))) {
        reply(res, 400, { { "error", "send audio and request as multipart parts" } });
        return;
    }
    const json body = json::parse(req.form.has_file("request") ? req.form.get_file("request").content : req.form.get_field("request"), nullptr, false);
    if (!body.is_object()) {
        reply(res, 400, { { "error", "request has to be a json object" } });
        return;
    }
    std::string file, where, want;
    int         rate = 0, channels = 0;
    bool        keep = false;
    try {
        file     = body.value("file", "");
        where    = body.value("device", g_device);
        want     = body.value("mode", "notes");
        rate     = body.value("rate", 44100);
        channels = body.value("channels", 1);
        keep     = body.value("keep", false);
    } catch (const json::exception &) {
        reply(res, 400, { { "error", "a setting in the request has the wrong type" } });
        return;
    }
    if (rate < 8000 || rate > 192000 || channels < 1 || channels > 2) {
        reply(res, 400, { { "error", "rate has to be 8000 to 192000 and channels 1 or 2" } });
        return;
    }
    if (want != "notes" && want != "mix" && want != "drums") {
        reply(res, 400, { { "error", "mode has to be notes, mix or drums" } });
        return;
    }
    if (file.empty()) file = find();
    std::error_code ec;
    if (file.empty() || !fs::is_regular_file(fs::u8path(file), ec)) {
        reply(res, 404, { { "error", "the note models are not installed" } });
        return;
    }
    const std::vector<float> pcm     = mono(req.form.get_file("audio").content, channels);
    const double             seconds = (double) pcm.size() / rate;
    if (seconds < 0.1 || seconds > kLongest) {
        reply(res, 400, { { "error", seconds < 0.1 ? "the audio is too short" : "the audio can be 20 minutes long at most" } });
        return;
    }
    const midi::Mode mode = want == "mix" ? midi::Mode::Mix : want == "drums" ? midi::Mode::Drums : midi::Mode::Notes;
    auto             gone = [&] { return req.is_connection_closed && req.is_connection_closed(); };

    std::lock_guard<std::mutex> lock(g_mu);
    g_done = 0;
    g_busy = true;
    try {
        if (gone()) throw Cancelled();
        const auto t0 = std::chrono::steady_clock::now();
        load(file, where.empty() ? "CPU" : where, mode, seconds);
        const midi::Transcription r = g_model->run(pcm, rate, mode, [&](double at) {
            g_done = at;
            if (gone()) throw Cancelled();
        });
        json                      tracks = json::array();
        size_t                    count  = 0;
        for (const midi::Track & t : r.tracks) {
            json notes = json::array();
            for (const midi::Hit & h : t.notes) notes.push_back({ std::round(h.on * 1e4) / 1e4, std::round(h.off * 1e4) / 1e4, h.pitch, h.vel });
            count += notes.size();
            tracks.push_back({ { "name", t.name }, { "program", t.program }, { "drums", t.drum }, { "notes", std::move(notes) } });
        }
        const double took = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        fprintf(stderr, "[notes] %.0f s of audio as %s: %zu notes on %zu tracks in %.2f s\n", seconds, want.c_str(), count, r.tracks.size(), took);
        reply(res, 200, { { "cents", std::round(r.cents * 10) / 10 }, { "tracks", tracks }, { "took", took } });
    } catch (const Cancelled &) {
        fprintf(stderr, "[notes] the caller left, stopped\n");
        reply(res, 499, { { "error", "cancelled" } });
    } catch (const std::exception & ex) {
        fprintf(stderr, "[notes] failed: %s\n", ex.what());
        keep = false;
        reply(res, 500, { { "error", ex.what() } });
    }
    if (!keep) unload();
    g_busy = false;
}

}  // namespace

void configure(const std::string & models_dir, const std::string & device) {
    g_dir    = models_dir;
    g_device = device;
    runo::memory_register("notes", [] { return release(); }, [] { return g_busy.load(); });
}

size_t release() {
    std::unique_lock<std::mutex> lock(g_mu, std::try_to_lock);
    if (!lock.owns_lock() || !g_model) return 0;
    const size_t bytes = g_model->bytes();
    unload();
    return bytes;
}

void add_routes(httplib::Server & svr) {
    svr.Get("/studio/notes/status", [](const httplib::Request &, httplib::Response & res) { reply(res, 200, status()); });
    // multipart: audio is raw f32 pcm, request is {"mode": "notes", "mix" or "drums", "rate", "channels", "file", "device", "keep"}
    svr.Post("/studio/notes", transcribe);
}

}  // namespace runo::notes
