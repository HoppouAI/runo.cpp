#include "studio.h"

#include "memory.h"

#include "../engines/studio/fx-encoder.h"

#include <nlohmann/json.hpp>

#include <atomic>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <memory>
#include <mutex>

using json   = nlohmann::json;
namespace fs = std::filesystem;

namespace runo::studio {
namespace {

struct Loaded {
    std::unique_ptr<hsvc::Device>           device;
    std::vector<std::unique_ptr<FxEncoder>> ears;
    std::vector<std::string>                files;
    std::string                             where;

    size_t bytes() const {
        size_t sum = 0;
        for (const auto & e : ears) sum += e->bytes();
        return sum;
    }
};

std::mutex              g_mu;  // held while the models load or listen
std::mutex              g_info;
std::string             g_dir, g_device;
std::atomic<bool>       g_loaded{ false };
std::shared_ptr<Loaded> g_model;

std::string utf8(const fs::path & p) {
    const auto s = p.u8string();
    return std::string(s.begin(), s.end());
}

struct Entry {
    std::string file, name;
};

std::vector<Entry> scan() {
    std::string dir;
    {
        std::lock_guard<std::mutex> lock(g_info);
        dir = g_dir;
    }
    std::vector<Entry> out;
    std::error_code    ec;
    if (dir.empty()) return out;
    for (const auto & f : fs::directory_iterator(fs::u8path(dir), ec)) {
        if (f.path().extension() != ".gguf") continue;
        try {
            hsvc::Weights head(utf8(f.path()), "runo-fx-encoder", nullptr);
            out.push_back({ utf8(f.path()), head.text("fx.name") });
        } catch (const std::exception &) {
        }
    }
    std::sort(out.begin(), out.end(), [](const Entry & a, const Entry & b) { return a.name < b.name; });
    return out;
}

void reply(httplib::Response & res, int status, const json & body) {
    res.status = status;
    res.set_content(body.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
}

json status() {
    json names = json::array();
    for (const Entry & e : scan()) names.push_back(e.name);
    std::lock_guard<std::mutex> lock(g_info);
    return { { "available", !names.empty() }, { "loaded", g_loaded.load() }, { "models", g_dir }, { "listeners", names } };
}

void unload() {
    if (g_model) fprintf(stderr, "[studio] unloaded the effect listeners\n");
    g_model.reset();
    g_loaded = false;
}

void load(const std::vector<Entry> & found, const std::string & where) {
    std::vector<std::string> files;
    size_t                   need = 0;
    std::error_code          ec;
    for (const Entry & e : found) {
        files.push_back(e.file);
        need += (size_t) fs::file_size(fs::u8path(e.file), ec);
    }
    if (g_model && g_model->where == where && g_model->files == files) return;
    g_model.reset();
    g_loaded = false;
    if (where != "CPU") runo::memory_make_room("studio", need + ((size_t) 1024 << 20), where);
    auto made    = std::make_shared<Loaded>();
    made->device = std::make_unique<hsvc::Device>(where);
    made->where  = where;
    for (const std::string & f : files) made->ears.push_back(std::make_unique<FxEncoder>(f, *made->device));
    made->files = files;
    g_model     = made;
    g_loaded    = true;
    fprintf(stderr, "[studio] loaded %zu effect listeners on %s (%.0f MB)\n", files.size(), ggml_backend_name(made->device->gpu), (double) made->bytes() / 1048576.0);
}

void listen(const httplib::Request & req, httplib::Response & res) {
    if (!req.form.has_file("audio") || !(req.form.has_file("request") || req.form.has_field("request"))) {
        reply(res, 400, { { "error", "send audio and request as multipart parts" } });
        return;
    }
    const json body = json::parse(req.form.has_file("request") ? req.form.get_file("request").content : req.form.get_field("request"), nullptr, false);
    if (!body.is_object()) {
        reply(res, 400, { { "error", "request has to be a json object" } });
        return;
    }
    int         count = 0;
    bool        keep  = false;
    std::string where;
    try {
        count = body.value("clips", 1);
        keep  = body.value("keep", false);
        where = body.value("device", g_device);
        if (body.contains("models")) {
            const std::string           dir = body["models"].get<std::string>();
            std::lock_guard<std::mutex> lock(g_info);
            g_dir = dir;
        }
    } catch (const json::exception &) {
        reply(res, 400, { { "error", "a setting in the request has the wrong type" } });
        return;
    }
    const std::string & raw = req.form.get_file("audio").content;
    const size_t        all = raw.size() / sizeof(float);
    if (count < 1 || count > 64 || all % ((size_t) count * 2) != 0) {
        reply(res, 400, { { "error", "clips has to be 1 to 64, and all of them stereo and equally long" } });
        return;
    }
    const size_t frames = all / count / 2;
    if (frames < 48000 || frames > 48000 * 30) {
        reply(res, 400, { { "error", "a clip has to be 1 to 30 seconds long" } });
        return;
    }
    const std::vector<Entry> found = scan();
    if (found.empty()) {
        reply(res, 404, { { "error", "the effect listening models are not installed" } });
        return;
    }
    std::vector<Clip> clips(count);
    for (int c = 0; c < count; c++) {
        clips[c].left.resize(frames);
        clips[c].right.resize(frames);
        for (size_t i = 0; i < frames; i++) {
            float pair[2];
            memcpy(pair, raw.data() + (c * frames + i) * sizeof(pair), sizeof(pair));
            clips[c].left[i]  = std::isfinite(pair[0]) ? pair[0] : 0.0f;
            clips[c].right[i] = std::isfinite(pair[1]) ? pair[1] : 0.0f;
        }
    }
    std::shared_ptr<Loaded> model;
    try {
        const auto t0 = std::chrono::steady_clock::now();
        {
            std::lock_guard<std::mutex> lock(g_mu);
            load(found, where.empty() ? "CPU" : where);
            model = g_model;
        }
        std::vector<FxEncoder::Pictures> pictures;
        for (const auto & e : model->ears) pictures.push_back(e->draw(clips));
        std::lock_guard<std::mutex> lock(g_mu);
        json                        models = json::array();
        for (size_t i = 0; i < model->ears.size(); i++) {
            FxEncoder & e = *model->ears[i];
            models.push_back({ { "name", e.name }, { "parts", e.parts() }, { "clips", e.listen(pictures[i]) } });
        }
        const double took = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        reply(res, 200, { { "models", models }, { "took", took } });
        model.reset();
        if (!keep) unload();
    } catch (const std::exception & ex) {
        fprintf(stderr, "[studio] failed: %s\n", ex.what());
        reply(res, 500, { { "error", ex.what() } });
        model.reset();
        std::lock_guard<std::mutex> lock(g_mu);
        unload();
    }
}

}  // namespace

void configure(const std::string & models_dir, const std::string & device) {
    g_dir    = models_dir;
    g_device = device;
    runo::memory_register("studio", [] { return release(); });
}

size_t release() {
    std::unique_lock<std::mutex> lock(g_mu, std::try_to_lock);
    if (!lock.owns_lock() || !g_model) return 0;
    const size_t bytes = g_model->bytes();
    unload();
    return bytes;
}

void add_routes(httplib::Server & svr) {
    svr.Get("/studio/status", [](const httplib::Request &, httplib::Response & res) { reply(res, 200, status()); });
    // {"path": "..."} is the folder with the effect listening models
    svr.Post("/studio/models", [](const httplib::Request & req, httplib::Response & res) {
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
    svr.Post("/studio/release", [](const httplib::Request &, httplib::Response & res) { reply(res, 200, { { "freed", release() } }); });
    // multipart: audio is raw f32 stereo pcm at 48 kHz with the clips back to back, request is {"clips", "models", "device", "keep"}
    svr.Post("/studio/effects/listen", listen);
}

}  // namespace runo::studio
