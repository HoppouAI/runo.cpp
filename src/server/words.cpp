#include "words.h"

#include "memory.h"

// windows.h leaves these behind
#undef near
#undef far
#undef small

#include "../engines/words/transcribe.h"

#include <nlohmann/json.hpp>

#include <atomic>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>

using json   = nlohmann::json;
namespace fs = std::filesystem;

namespace runo::words {
namespace {

constexpr double kMostSeconds = 30 * 60;

struct Cancelled {};

std::mutex                   g_mu;  // held while a recording is being worked on
std::string                  g_device;
std::atomic<bool>            g_loaded{ false }, g_busy{ false };
std::atomic<double>          g_done{ 0 };
std::unique_ptr<Transcriber> g_model;
std::string                  g_key;

void reply(httplib::Response & res, int status, const json & body) {
    res.status = status;
    res.set_content(body.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
}

void unload() {
    if (g_model) fprintf(stderr, "[words] unloaded the transcription model\n");
    g_model.reset();
    g_loaded = false;
}

void load(const std::string & file, const std::string & audio, const std::string & where, int pieces) {
    const std::string key = file + "\n" + audio + "\n" + where;
    if (g_model && g_key != key) unload();
    const size_t work = Pen::kv(std::min(pieces, (int) Pen::kSeats)) + ((size_t) 900 << 20);
    if (where != "CPU") runo::memory_make_room("words", work + (g_model ? 0 : (size_t) (fs::file_size(fs::u8path(file)) + fs::file_size(fs::u8path(audio)))), where);
    if (g_model) return;
    const auto t0 = std::chrono::steady_clock::now();
    g_model       = std::make_unique<Transcriber>(file, audio, where);
    g_key         = key;
    g_loaded      = true;
    fprintf(stderr, "[words] loaded %s on %s in %.2f s\n", file.c_str(), where.c_str(), std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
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
    std::string file, audio, where, language, hint;
    double      piece = 30;
    bool        keep  = false;
    try {
        file     = body.value("file", "");
        audio    = body.value("audio_file", "");
        where    = body.value("device", g_device);
        language = body.value("language", "");
        hint     = body.value("hint", "");
        piece    = body.value("piece", 30.0);
        keep     = body.value("keep", false);
    } catch (const json::exception &) {
        reply(res, 400, { { "error", "a setting in the request has the wrong type" } });
        return;
    }
    if (!(piece >= 8 && piece <= 40)) {
        reply(res, 400, { { "error", "piece has to be 8 to 40 seconds" } });
        return;
    }
    std::error_code ec;
    if (file.empty() || audio.empty() || !fs::is_regular_file(fs::u8path(file), ec) || !fs::is_regular_file(fs::u8path(audio), ec)) {
        reply(res, 404, { { "error", "the transcription model is not installed" } });
        return;
    }
    const std::string & raw = req.form.get_file("audio").content;
    std::vector<float>  pcm(raw.size() / sizeof(float));
    if (!pcm.empty()) memcpy(pcm.data(), raw.data(), pcm.size() * sizeof(float));
    for (float & v : pcm)
        if (!std::isfinite(v)) v = 0;
    const double seconds = (double) pcm.size() / kRate;
    if (seconds < 0.1 || seconds > kMostSeconds) {
        reply(res, 400, { { "error", seconds < 0.1 ? "the audio is too short" : "the audio can be 30 minutes long at most" } });
        return;
    }
    if (pcm.size() < (size_t) kRate / 2) pcm.resize((size_t) kRate / 2, 0.0f);
    auto gone = [&] { return req.is_connection_closed && req.is_connection_closed(); };

    std::lock_guard<std::mutex> lock(g_mu);
    g_done = 0;
    g_busy = true;
    try {
        if (gone()) throw Cancelled();
        const auto t0 = std::chrono::steady_clock::now();
        load(file, audio, where.empty() ? "CPU" : where, (int) std::ceil(seconds / piece));
        const std::vector<Piece> pieces = g_model->run(pcm, piece, language, hint, [&](double at) {
            g_done = at;
            if (gone()) throw Cancelled();
        });
        json                          list = json::array();
        std::string                   text;
        std::map<std::string, size_t> spoken;
        for (const Piece & p : pieces) {
            list.push_back({ { "start", (double) p.from / kRate }, { "end", (double) p.to / kRate }, { "language", p.language }, { "text", p.text } });
            text += (text.empty() ? "" : "\n") + p.text;
            if (!p.language.empty()) spoken[p.language] += p.text.size();
        }
        std::string most;
        for (const auto & [name, n] : spoken)
            if (most.empty() || n > spoken[most]) most = name;
        const double took = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        fprintf(stderr, "[words] transcribed %.0f s of audio in %.2f s\n", seconds, took);
        reply(res, 200, { { "text", text }, { "language", most }, { "pieces", list }, { "seconds", seconds }, { "took", took } });
    } catch (const Cancelled &) {
        fprintf(stderr, "[words] the caller left, stopped\n");
        reply(res, 499, { { "error", "cancelled" } });
    } catch (const std::exception & ex) {
        fprintf(stderr, "[words] failed: %s\n", ex.what());
        keep = false;
        reply(res, 500, { { "error", ex.what() } });
    }
    if (!keep) unload();
    g_busy = false;
}

}  // namespace

void configure(const std::string & device) {
    g_device = device;
    runo::memory_register("words", [] { return release(); }, [] { return g_busy.load(); });
}

size_t release() {
    std::unique_lock<std::mutex> lock(g_mu, std::try_to_lock);
    if (!lock.owns_lock() || !g_model) return 0;
    const size_t bytes = g_model->bytes();
    unload();
    return bytes;
}

void add_routes(httplib::Server & svr) {
    svr.Get("/words/status", [](const httplib::Request &, httplib::Response & res) {
        json r = { { "loaded", g_loaded.load() }, { "busy", g_busy.load() } };
        if (g_busy) r["progress"] = g_done.load();
        reply(res, 200, r);
    });
    // multipart: audio is raw f32 mono 16 kHz pcm, request is {"file", "audio_file", "language", "hint", "piece", "device", "keep"}
    svr.Post("/words/transcribe", transcribe);
}

}  // namespace runo::words
