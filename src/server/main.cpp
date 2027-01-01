// runo-server: every Runo engine in one process on one port, each one under its own prefix
#include "jobs.h"
#include "logs.h"
#include "lyrics.h"
#include "memory.h"
#include "midi.h"
#include "routes.h"
#include "studio.h"
#include "version.h"
#include "voice.h"
#include "words.h"

#include "ggml-backend.h"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <set>
#include <shared_mutex>
#include <string>
#include <thread>
#include <vector>

namespace ace {
int  start(int argc, char ** argv, runo::Routes & svr);
void stop();
}  // namespace ace

namespace yue2::server {
int  start(int argc, char ** argv, runo::Routes & svr);
void stop();
}  // namespace yue2::server

namespace flash::server {
int  start(int argc, char ** argv, runo::Routes & svr);
void stop();
}  // namespace flash::server

using json = nlohmann::json;

namespace {

enum class State { stopped, starting, running, failed, stopping };

const char * state_name(State s) {
    switch (s) {
        case State::stopped:  return "stopped";
        case State::starting: return "starting";
        case State::running:  return "running";
        case State::failed:   return "failed";
        case State::stopping: return "stopping";
    }
    return "unknown";
}

struct Engine {
    using StartFn = int (*)(int, char **, runo::Routes &);
    using StopFn  = void (*)();

    Engine(const char * n, StartFn s, StopFn t, bool flags) : name(n), start_fn(s), stop_fn(t), device_flags(flags) {}

    const char *             name;
    StartFn                  start_fn;
    StopFn                   stop_fn;
    bool                     device_flags;  // takes --device and --threads, acestep reads its device from GGML_BACKEND
    std::vector<std::string> args;          // without the engine prefix, as the old server took them
    std::string              device;
    runo::Routes             routes;
    std::shared_mutex        inflight;
    std::mutex               life;  // one start or stop at a time
    std::atomic<State>       state{ State::stopped };
    std::string              message;
    std::thread              loader;
};

Engine g_engines[] = {
    { "ace", ace::start, ace::stop, false },
    { "yue2", yue2::server::start, yue2::server::stop, true },
    { "flash", flash::server::start, flash::server::stop, true },
};

httplib::Server * g_server = nullptr;

Engine * find_engine(const std::string & name) {
    for (auto & e : g_engines) {
        if (name == e.name) return &e;
    }
    return nullptr;
}

bool has_arg(const std::vector<std::string> & args, const char * name) {
    for (const auto & a : args) {
        if (a == name) return true;
    }
    return false;
}

std::string get_arg(const std::vector<std::string> & args, const char * name) {
    for (size_t i = 0; i + 1 < args.size(); i++) {
        if (args[i] == name) return args[i + 1];
    }
    return "";
}

bool configured(const Engine & e) {
    return has_arg(e.args, "--models") || has_arg(e.args, "--model");
}

void run_start(Engine & e) {
    std::lock_guard<std::mutex> life(e.life);
    if (e.state == State::running) return;
    e.state   = State::starting;
    e.message = "";
    std::vector<std::string> words = { std::string("runo-") + e.name };
    for (const auto & a : e.args) words.push_back(a);
    if (e.device_flags && !e.device.empty() && !has_arg(e.args, "--device")) {
        words.push_back("--device");
        words.push_back(e.device);
    }
    std::vector<char *> argv;
    for (auto & w : words) argv.push_back(&w[0]);
    argv.push_back(nullptr);
    fprintf(stderr, "[runo] starting %s on %s\n", e.name, e.device.empty() ? "the default device" : e.device.c_str());
    int rc = 1;
    try {
        rc = e.start_fn((int) words.size(), argv.data(), e.routes);
    } catch (const std::exception & ex) {
        e.message = ex.what();
    }
    if (rc != 0) {
        e.stop_fn();
        e.routes.clear();
        if (e.message.empty()) e.message = "start failed, see the log";
        e.state = State::failed;
        fprintf(stderr, "[runo] %s failed to start: %s\n", e.name, e.message.c_str());
        return;
    }
    {
        std::unique_lock<std::shared_mutex> lock(e.inflight);
        e.state = State::running;
    }
    fprintf(stderr, "[runo] %s is ready\n", e.name);
}

void run_stop(Engine & e) {
    std::lock_guard<std::mutex> life(e.life);
    if (e.state != State::running) return;
    e.state = State::stopping;
    // new requests get a 503 now, wait for the ones already inside the engine
    std::unique_lock<std::shared_mutex> lock(e.inflight);
    e.stop_fn();
    e.routes.clear();
    e.state = State::stopped;
    fprintf(stderr, "[runo] %s stopped\n", e.name);
}

void start_async(Engine & e) {
    if (e.loader.joinable()) e.loader.join();
    // callers polling /engines right after this must not see an old failed state
    if (e.state != State::running) {
        e.message = "";
        e.state   = State::starting;
    }
    e.loader = std::thread([&e] { run_start(e); });
}

void json_reply(httplib::Response & res, int status, const json & body) {
    res.status = status;
    res.set_content(body.dump(), "application/json");
}

json engine_json(const Engine & e) {
    return {
        { "name", e.name },     { "state", state_name(e.state) }, { "message", e.message },
        { "device", e.device }, { "configured", configured(e) },  { "args", e.args },
    };
}

void dispatch(const httplib::Request & req, httplib::Response & res) {
    Engine * e = find_engine(req.matches[1].str());
    if (!e) {
        json_reply(res, 404, { { "error", "unknown engine" } });
        return;
    }
    std::string path = req.matches[2].str();
    if (path.empty()) path = "/";
    std::shared_lock<std::shared_mutex> lock(e->inflight);
    if (e->state != State::running) {
        if (path == "/logs") {
            lock.unlock();
            runo::logs_handler(req, res);
            return;
        }
        json_reply(res, 503, { { "error", std::string(e->name) + " is " + state_name(e->state) }, { "state", state_name(e->state) }, { "message", e->message } });
        return;
    }
    const runo::Routes::Handler * h = e->routes.find(req.method, path);
    if (!h) {
        if (path == "/logs") {
            lock.unlock();
            runo::logs_handler(req, res);
            return;
        }
        json_reply(res, 404, { { "error", "no " + req.method + " " + path + " on " + e->name } });
        return;
    }
    (*h)(req, res);
}

// the device every engine lands on unless told otherwise, first gpu of the wanted family
std::string default_device(const std::string & backend, int index) {
    ggml_backend_load_all();
    std::vector<const char *> prefixes;
    if (backend == "cpu") return "CPU";
    if (backend == "cuda") prefixes = { "CUDA" };
    else if (backend == "vulkan") prefixes = { "Vulkan" };
    else if (backend == "metal") prefixes = { "MTL", "Metal" };
    else if (backend == "rocm" || backend == "hip") prefixes = { "ROCm", "HIP" };
    else prefixes = { "CUDA", "ROCm", "HIP", "MTL", "Metal", "Vulkan" };
    for (const char * p : prefixes) {
        int seen = 0;
        for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) continue;
            const char * name = ggml_backend_dev_name(dev);
            if (strncmp(name, p, strlen(p)) != 0) continue;
            if (seen++ == index) return name;
        }
    }
    if (backend == "auto") return "CPU";
    // the release is vulkan only, so a cuda pick from older settings lands on the same card through vulkan
    const std::string any = default_device("auto", index);
    if (any == "CPU") return "";
    fprintf(stderr, "[runo] this build has no %s, using %s\n", backend.c_str(), any.c_str());
    return any;
}

void set_env(const char * name, const std::string & value) {
#ifdef _WIN32
    _putenv_s(name, value.c_str());
#else
    setenv(name, value.c_str(), 1);
#endif
}

std::string take_arg(std::vector<std::string> & args, const char * name) {
    for (size_t i = 0; i + 1 < args.size(); i++) {
        if (args[i] == name) {
            std::string v = args[i + 1];
            args.erase(args.begin() + (long) i, args.begin() + (long) i + 2);
            return v;
        }
    }
    return "";
}

std::string g_backend = "auto";
int         g_threads = 0;

// turns --gpu and --device into the engine's device, at boot and whenever a restart brings new options
void configure(Engine & e) {
    const std::string gpu = take_arg(e.args, "--gpu");
    std::string       dev = e.device_flags ? get_arg(e.args, "--device") : take_arg(e.args, "--device");
    if (dev.empty()) dev = default_device(g_backend, gpu.empty() ? 0 : std::atoi(gpu.c_str()));
    if (dev.empty()) {
        fprintf(stderr, "[runo] no %s device found for %s, using the cpu\n", g_backend.c_str(), e.name);
        dev = "CPU";
    }
    e.device = dev;
    // flash and yue2 put their decoders, encoders and transcriber on a second card
    const std::string helper = take_arg(e.args, "--helper-gpu");
    if (!helper.empty() && !has_arg(e.args, "--helper-device") && dev != "CPU") {
        const std::string hdev = default_device(g_backend, std::atoi(helper.c_str()));
        if (hdev.empty() || hdev == "CPU") fprintf(stderr, "[runo] no gpu %s for the %s helper, it stays on %s\n", helper.c_str(), e.name, dev.c_str());
        else if (hdev != dev) {
            e.args.push_back("--helper-device");
            e.args.push_back(hdev);
        }
    }
    if (e.device_flags && g_threads > 0 && !has_arg(e.args, "--threads")) {
        e.args.push_back("--threads");
        e.args.push_back(std::to_string(g_threads));
    }
    std::set<std::string> cards = { dev };
    for (const char * f : { "--helper-device", "--decoder-device" }) {
        const std::string also = get_arg(e.args, f);
        if (!also.empty()) cards.insert(also);
    }
    runo::memory_cards(e.name, cards);
    // acestep picks its device from this variable when it first loads a model
    if (e.name == std::string("ace")) set_env("GGML_BACKEND", dev);
    // flash keeps its lm off the gpu when it runs on the cpu
    if (e.name == std::string("flash") && dev == "CPU") {
        for (const char * f : { "--lm-gpu-layers", "--audiotok-gpu-layers" }) {
            if (!has_arg(e.args, f)) {
                e.args.push_back(f);
                e.args.push_back("0");
            }
        }
    }
}

void on_signal(int) {
    if (g_server) g_server->stop();
}

void usage() {
    fprintf(stderr,
            "runo-server %s: every Runo engine in one process\n\n"
            "Usage: runo-server [--host 127.0.0.1] [--port 8085] [--backend auto|cuda|vulkan|metal|cpu]\n"
            "                   [--ace-models <dir>] [--yue2-models <dir>] [--flash-models <dir>] ...\n"
            "                   [--lyrics-model <gguf>] [--voice-models <dir>] [--studio-models <dir>]\n\n"
            "Engine options take the engine name as a prefix and are handed to that engine as the\n"
            "old servers took them, for example --flash-loras <dir> or --yue2-kv-type q8_0.\n"
            "An engine starts when its models are given. --<engine>-gpu <n> picks the n-th gpu of\n"
            "the backend for that engine, --<engine>-device <name> names the device outright.\n"
            "--flash-helper-gpu <n> and --yue2-helper-gpu <n> move the decoders, encoders and\n"
            "SheetSage2 to a second gpu while the language models stay on the first.\n\n"
            "Routes: /ace/..., /yue2/..., /flash/... are the old engine APIs. GET /health, GET /engines,\n"
            "POST /engines/<name>/start|stop|restart (optional json body {\"args\": [...]}), GET /logs,\n"
            "POST /lyrics/align, POST /lyrics/model, GET /lyrics/status for the lyrics aligner,\n"
            "POST /voice/convert, POST /voice/models, GET /voice/status for voice conversion,\n"
            "POST /studio/effects/listen, POST /studio/models, GET /studio/status for matching effects,\n"
            "POST /studio/notes, GET /studio/notes/status for turning recordings into notes,\n"
            "POST /words/transcribe, GET /words/status for writing down what is sung.\n",
            RUNO_VERSION);
}

}  // namespace

int main(int argc, char ** argv) {
    std::string host    = "127.0.0.1";
    int         port    = 8085;
    std::string backend = "auto";
    int         threads = 0;
    std::vector<std::string> * target = nullptr;
    std::string *              value  = nullptr;
    std::string                port_s, threads_s, lyrics_model, voice_models, voice_gpu, studio_models, unknown;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        if (a == "--help" || a == "-h") {
            usage();
            return 0;
        }
        if (a.rfind("--", 0) == 0) {
            target = nullptr;
            value  = nullptr;
            Engine * hit = nullptr;
            for (auto & e : g_engines) {
                const std::string prefix = std::string("--") + e.name + "-";
                if (a.rfind(prefix, 0) == 0) {
                    hit = &e;
                    e.args.push_back("--" + a.substr(prefix.size()));
                    target = &e.args;
                    break;
                }
            }
            if (hit) continue;
            if (a == "--host") value = &host;
            else if (a == "--port") value = &port_s;
            else if (a == "--backend") value = &backend;
            else if (a == "--threads") value = &threads_s;
            else if (a == "--lyrics-model") value = &lyrics_model;
            else if (a == "--voice-models") value = &voice_models;
            else if (a == "--voice-gpu") value = &voice_gpu;
            else if (a == "--studio-models") value = &studio_models;
            else {
                unknown = a;
                break;
            }
            continue;
        }
        if (value) {
            *value = a;
            value  = nullptr;
        } else if (target) {
            target->push_back(a);
        } else {
            unknown = a;
            break;
        }
    }
    if (!unknown.empty()) {
        fprintf(stderr, "runo-server: unknown option %s\n\n", unknown.c_str());
        usage();
        return 1;
    }
    if (!port_s.empty()) port = std::atoi(port_s.c_str());
    if (!threads_s.empty()) threads = std::atoi(threads_s.c_str());

    g_backend = backend;
    g_threads = threads;
    runo::logs_start();
    fprintf(stderr, "[runo] runo-server %s\n", RUNO_VERSION);
    for (auto & e : g_engines) configure(e);
    {
        const std::string dev = default_device(g_backend, 0);
        runo::lyrics::configure(lyrics_model, dev.empty() ? "CPU" : dev);
        const std::string own = voice_gpu.empty() ? dev : default_device(g_backend, std::atoi(voice_gpu.c_str()));
        runo::voice::configure(voice_models, own.empty() ? "CPU" : own);
        runo::studio::configure(studio_models, own.empty() ? "CPU" : own);
        runo::notes::configure(studio_models, own.empty() ? "CPU" : own);
        runo::words::configure(own.empty() ? "CPU" : own);
    }

    httplib::Server svr;
    g_server = &svr;
    svr.new_task_queue = [] { return new httplib::ThreadPool(64); };
    svr.set_read_timeout(600);
    svr.set_write_timeout(600);
    // flash /encode takes raw f32 stereo, a 10 minute song is 230 MB
    svr.set_payload_max_length((size_t) 512 * 1024 * 1024);
    svr.set_socket_options([](socket_t sock) {
        int one = 1;
#ifdef _WIN32
        // reuseaddr on windows lets a second server grab a port that is already listening
        setsockopt(sock, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, (const char *) &one, sizeof(one));
#else
        setsockopt(sock, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
#endif
    });

    svr.Get("/health", [](const httplib::Request &, httplib::Response & res) { json_reply(res, 200, { { "status", "ok" } }); });
    svr.Get("/logs", runo::logs_handler);
    // every engine drops the models no job is using, the next song loads them again
    svr.Post("/memory/free", [](const httplib::Request &, httplib::Response & res) {
        const size_t before = runo::memory_free();
        runo::memory_make_room("", SIZE_MAX);
        const size_t after = runo::memory_free();
        json_reply(res, 200, { { "freed_mb", after > before ? (after - before) >> 20 : 0 }, { "free_mb", after >> 20 } });
    });
    svr.Get("/engines", [&](const httplib::Request &, httplib::Response & res) {
        json list = json::array();
        for (auto & e : g_engines) list.push_back(engine_json(e));
        json devices = json::array();
        for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            size_t             free_b = 0, total_b = 0;
            ggml_backend_dev_memory(dev, &free_b, &total_b);
            devices.push_back({ { "name", ggml_backend_dev_name(dev) }, { "description", ggml_backend_dev_description(dev) }, { "free", free_b }, { "total", total_b } });
        }
        json_reply(res, 200, { { "version", RUNO_VERSION }, { "backend", backend }, { "engines", list }, { "devices", devices } });
    });
    svr.Post(R"(/engines/(\w+)/(start|stop|restart))", [](const httplib::Request & req, httplib::Response & res) {
        Engine * e = find_engine(req.matches[1].str());
        if (!e) {
            json_reply(res, 404, { { "error", "unknown engine" } });
            return;
        }
        const std::string action = req.matches[2].str();
        if (!req.body.empty()) {
            try {
                json body = json::parse(req.body);
                if (body.contains("args")) {
                    std::lock_guard<std::mutex> life(e->life);
                    e->args = body["args"].get<std::vector<std::string>>();
                    configure(*e);
                }
            } catch (const std::exception & ex) {
                json_reply(res, 400, { { "error", std::string("bad json: ") + ex.what() } });
                return;
            }
        }
        if (action == "stop" || action == "restart") run_stop(*e);
        if (action == "start" || action == "restart") {
            if (!configured(*e)) {
                json_reply(res, 400, { { "error", std::string(e->name) + " has no models configured" } });
                return;
            }
            start_async(*e);
        }
        json_reply(res, 200, engine_json(*e));
    });
    // ws://host/jobs/ws?engine=flash&id=a,b streams each job's status about 4 times a second until it ends
    svr.WebSocket("/jobs/ws", [](const httplib::Request & req, httplib::ws::WebSocket & ws) {
        std::string              engine = req.has_param("engine") ? req.get_param_value("engine") : "flash";
        const bool               keep   = req.get_param_value("keep") == "1";
        std::vector<std::string> watched;
        auto                     watch = [&](const std::string & list) {
            size_t at = 0;
            while (at <= list.size()) {
                size_t      comma = list.find(',', at);
                std::string id    = list.substr(at, comma == std::string::npos ? std::string::npos : comma - at);
                if (!id.empty() && std::find(watched.begin(), watched.end(), id) == watched.end()) watched.push_back(id);
                if (comma == std::string::npos) break;
                at = comma + 1;
            }
        };
        watch(req.get_param_value("id"));
        ws.set_read_timeout(0, 250000);
        while (ws.is_open()) {
            for (auto it = watched.begin(); it != watched.end();) {
                std::string body = runo::job_status(engine, *it);
                bool        over = body.empty();
                if (over) body = json({ { "id", *it }, { "engine", engine }, { "status", "unknown" } }).dump();
                else {
                    json j = json::parse(body, nullptr, false);
                    const std::string status = j.is_object() ? j.value("status", "") : "";
                    over = status != "queued" && status != "running";
                    if (j.is_object() && !j.contains("engine")) {
                        j["engine"] = engine;
                        body        = j.dump(-1, ' ', false, json::error_handler_t::replace);
                    }
                }
                if (!ws.send(body)) return;
                it = over ? watched.erase(it) : it + 1;
            }
            if (watched.empty() && !keep) break;
            std::string msg;
            const auto  r = ws.read(msg);
            if (r == httplib::ws::Fail) return;
            if (r == httplib::ws::Text) {
                json m = json::parse(msg, nullptr, false);
                if (!m.is_object()) continue;
                if (m.contains("engine") && m["engine"].is_string()) engine = m["engine"].get<std::string>();
                if (m.contains("watch") && m["watch"].is_array()) {
                    for (const auto & id : m["watch"]) {
                        if (id.is_string()) watch(id.get<std::string>());
                    }
                }
            }
        }
        ws.close();
    });
    runo::lyrics::add_routes(svr);
    runo::voice::add_routes(svr);
    runo::studio::add_routes(svr);
    runo::notes::add_routes(svr);
    runo::words::add_routes(svr);
    const char * engine_route = R"(/(ace|yue2|flash)(/.*)?)";
    svr.Get(engine_route, dispatch);
    svr.Post(engine_route, dispatch);
    svr.Put(engine_route, dispatch);
    svr.Delete(engine_route, dispatch);

    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);

    // engines load one after another in the background so the port answers right away
    std::thread boot([] {
        for (auto & e : g_engines) {
            if (configured(e)) run_start(e);
        }
    });

    fprintf(stderr, "[runo] listening on http://%s:%d\n", host.c_str(), port);
    int rc = 0;
    if (!svr.listen(host, port)) {
        fprintf(stderr, "[runo] FATAL: cannot bind %s:%d\n", host.c_str(), port);
        rc = 1;
    }
    boot.join();
    for (auto & e : g_engines) {
        if (e.loader.joinable()) e.loader.join();
    }
    for (int i = (int) (sizeof(g_engines) / sizeof(g_engines[0])) - 1; i >= 0; i--) run_stop(g_engines[i]);
    runo::voice::release();
    runo::studio::release();
    runo::notes::release();
    runo::words::release();
    fprintf(stderr, "[runo] bye\n");
    runo::logs_stop();
    return rc;
}
