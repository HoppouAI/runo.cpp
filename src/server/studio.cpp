#include "studio.h"

#include "memory.h"

#include "../engines/studio/fx-encoder.h"

#include <nlohmann/json.hpp>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <deque>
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
std::mutex              g_swap;  // only for a look at g_model or putting another one in, g_mu comes first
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

void put(std::shared_ptr<Loaded> model) {
    {
        std::lock_guard<std::mutex> lock(g_swap);
        std::swap(g_model, model);
        g_loaded = g_model != nullptr;
    }
}

void unload() {
    if (g_model) fprintf(stderr, "[studio] unloaded the effect listeners\n");
    put(nullptr);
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
    put(nullptr);
    if (where != "CPU") runo::memory_make_room("studio", need + ((size_t) 1024 << 20), where);
    auto made    = std::make_shared<Loaded>();
    made->device = std::make_unique<hsvc::Device>(where);
    made->where  = where;
    for (const std::string & f : files) made->ears.push_back(std::make_unique<FxEncoder>(f, *made->device));
    made->files = files;
    put(made);
    fprintf(stderr, "[studio] loaded %zu effect listeners on %s (%.0f MB)\n", files.size(), ggml_backend_name(made->device->gpu), (double) made->bytes() / 1048576.0);
}

// the models when they are ready, without waiting for a batch on the gpu
std::shared_ptr<Loaded> loaded(const std::vector<Entry> & found, const std::string & where) {
    std::lock_guard<std::mutex> lock(g_swap);
    if (!g_model || g_model->where != where || g_model->files.size() != found.size()) return nullptr;
    for (size_t i = 0; i < found.size(); i++)
        if (g_model->files[i] != found[i].file) return nullptr;
    return g_model;
}

// the last one to let go of unloaded models frees them, that can't happen next to a batch on the gpu
struct Borrowed {
    std::shared_ptr<Loaded> model;

    ~Borrowed() {
        if (!model) return;
        {
            std::lock_guard<std::mutex> lock(g_swap);
            if (g_model == model) {
                model.reset();
                return;
            }
        }
        std::lock_guard<std::mutex> lock(g_mu);
        model.reset();
    }
};

// splits the cpu between the requests that draw right now
struct FairShare {
    static inline std::atomic<int> drawing{ 0 };
    const int                      before = hsvc::most_threads;

    FairShare() { hsvc::most_threads = std::clamp((int) std::thread::hardware_concurrency() / 2 / ++drawing, 1, before); }
    ~FairShare() {
        drawing--;
        hsvc::most_threads = before;
    }
};

using Heard = std::vector<std::vector<std::vector<std::vector<float>>>>;  // model, clip, part, number

// a request that has its pictures ready and wants the gpu
struct Waiting {
    Loaded *                         model;
    std::vector<FxEncoder::Pictures> pictures;
    Heard                            heard;
    std::string                      error;
    bool                             done = false;
};

constexpr size_t        kTogether = 16;  // clips
std::mutex              g_line_mu;
std::condition_variable g_line_cv;
std::deque<Waiting *>   g_line;
bool                    g_busy = false;

void hear(const std::vector<Waiting *> & group) {
    try {
        std::lock_guard<std::mutex> lock(g_mu);
        Loaded &                    model = *group[0]->model;
        for (size_t m = 0; m < model.ears.size(); m++) {
            FxEncoder::Pictures all;
            all.frames = group[0]->pictures[m].frames;
            for (const Waiting * w : group) {
                all.clips += w->pictures[m].clips;
                all.data.insert(all.data.end(), w->pictures[m].data.begin(), w->pictures[m].data.end());
            }
            auto   heard = model.ears[m]->listen(all);
            size_t at    = 0;
            for (Waiting * w : group) {
                const size_t n = w->pictures[m].clips;
                w->heard.emplace_back(std::make_move_iterator(heard.begin() + at), std::make_move_iterator(heard.begin() + at + n));
                at += n;
            }
        }
    } catch (const std::exception & ex) {
        for (Waiting * w : group) w->error = ex.what();
    }
}

bool fits(const Waiting & a, const Waiting & b) {
    if (a.model != b.model) return false;
    for (size_t m = 0; m < a.pictures.size(); m++)
        if (a.pictures[m].frames != b.pictures[m].frames) return false;
    return true;
}

// whoever finds the gpu free runs everything in line that has the same length, the others wait for their result
void hear_together(Waiting & mine) {
    std::unique_lock<std::mutex> lock(g_line_mu);
    g_line.push_back(&mine);
    while (true) {
        g_line_cv.wait(lock, [&] { return mine.done || !g_busy; });
        if (mine.done) break;
        g_busy = true;
        std::vector<Waiting *> group;
        size_t                 clips = 0;
        for (auto it = g_line.begin(); it != g_line.end();) {
            Waiting *    w = *it;
            const size_t n = w->pictures[0].clips;
            if (group.empty() || (fits(*w, *group[0]) && clips + n <= kTogether)) {
                group.push_back(w);
                clips += n;
                it = g_line.erase(it);
            } else {
                ++it;
            }
        }
        lock.unlock();
        hear(group);
        lock.lock();
        for (Waiting * w : group) w->done = true;
        g_busy = false;
        g_line_cv.notify_all();
    }
    lock.unlock();
    if (!mine.error.empty()) throw std::runtime_error(mine.error);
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
    Borrowed held;
    auto &   model = held.model;
    try {
        const auto t0 = std::chrono::steady_clock::now();
        if (where.empty()) where = "CPU";
        model = loaded(found, where);
        if (!model) {
            std::lock_guard<std::mutex> lock(g_mu);
            load(found, where);
            model = g_model;
        }
        Waiting mine{ model.get() };
        {
            FairShare share;
            for (const auto & e : model->ears) mine.pictures.push_back(e->draw(clips));
        }
        hear_together(mine);
        json models = json::array();
        for (size_t i = 0; i < model->ears.size(); i++) models.push_back({ { "name", model->ears[i]->name }, { "parts", model->ears[i]->parts() }, { "clips", mine.heard[i] } });
        const double took = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        reply(res, 200, { { "models", models }, { "took", took } });
        if (!keep) {
            std::lock_guard<std::mutex> lock(g_mu);
            if (g_model == model) unload();
            model.reset();
        }
    } catch (const std::exception & ex) {
        fprintf(stderr, "[studio] failed: %s\n", ex.what());
        reply(res, 500, { { "error", ex.what() } });
        std::lock_guard<std::mutex> lock(g_mu);
        model.reset();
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
