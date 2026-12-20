#include "common/log.h"
#include "server/handlers.h"
#include "../../../server/bridge.h"
#include "../../../server/jobs.h"
#include "../../../server/memory.h"

#include <atomic>
#include <shared_mutex>
#include <chrono>
#include <cstdio>
#include <thread>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace yue2 {
#include "args.h"
}

namespace yue2::server {

namespace {

std::unique_ptr<ServerState> g_state;
std::thread                  g_idler;
std::atomic<bool>            g_quit{ false };
std::shared_mutex            g_bridged;  // renders for other engines hold it shared so stop waits for them

// another engine's codec tokens through our renderer and vae, streamed back as they settle
bool render_codes(const runo::CodecRender & r, std::string * err) {
    std::shared_lock<std::shared_mutex> alive(g_bridged);
    if (!g_state) {
        if (err) *err = "yue2 is not running";
        return false;
    }
    nlohmann::json j = { { "tags", r.tags }, { "lyrics", r.lyrics.empty() ? std::string("[Instrumental]") : r.lyrics }, { "cot", r.abc.empty() ? "off" : "full" },
                         { "seed", r.seed }, { "stream", true }, { "stage", "audio" }, { "output_format", "wav16" } };
    if (!r.abc.empty()) j["abc"] = r.abc;
    if (r.steps > 0) j["ode_steps"] = r.steps;
    if (!r.solver.empty()) j["solver"] = r.solver;
    if (!r.vae.empty()) j["vae"] = r.vae;
    Request request;
    if (!request_from_json(j, request, err)) return false;
    if (!r.ref_tokens.empty() && r.ref_latents.size() == r.ref_tokens.size() * (size_t) proto::LATENT_DIM) {
        for (int c : r.ref_tokens) {
            if (c < 0 || c >= proto::CODEC_SIZE) {
                if (err) *err = "yue2 ref_tokens out of range";
                return false;
            }
        }
        request.ref_tokens.assign(r.ref_tokens.begin(), r.ref_tokens.end());
        request.ref_latents = r.ref_latents;
        request.ref_every   = true;
    }
    if (!r.model.empty() && !g_state->service.find("lm", r.model)) {
        if (err) *err = "unknown yue2 model '" + r.model + "'";
        return false;
    }
    if (!g_state->service.find("vae", r.vae)) {
        if (err) *err = r.vae.empty() ? "yue2 has no vae to render with" : "unknown yue2 vae '" + r.vae + "'";
        return false;
    }
    Callbacks cb;
    cb.cancelled = r.cancelled;
    cb.feed      = [&r](std::vector<int32_t> & more) {
        std::vector<int> got;
        const bool       going = r.pull(got);
        more.assign(got.begin(), got.end());
        return going;
    };
    cb.on_audio = [&r](const Audio & piece, int) {
        Audio a = piece.sample_rate == 48000 ? piece : audio_resample(piece, 48000);
        const size_t frames = a.channels ? a.samples.size() / (size_t) a.channels : 0;
        if (a.channels == 2) {
            r.audio(a.samples.data(), frames);
            return;
        }
        std::vector<float> stereo(frames * 2);
        for (size_t i = 0; i < frames; i++) stereo[i * 2] = stereo[i * 2 + 1] = a.samples[i * (size_t) a.channels];
        r.audio(stereo.data(), frames);
    };
    return g_state->service.stream_codes(request, r.model, cb, err);
}

// for other engines: everything goes unless a job holds the service
size_t release_idle() {
    std::unique_lock<std::shared_mutex> lock(g_state->service.work_mutex(), std::try_to_lock);
    if (!lock.owns_lock() || !g_state->service.any_loaded()) return 0;
    const size_t before = runo::memory_free(g_state->service.options().device);
    g_state->service.unload_all();
    const size_t after = runo::memory_free(g_state->service.options().device);
    return after > before ? after - before : 1;
}

void usage() {
    fprintf(stderr,
            "yue2: YuE2 song generation and SheetSage2 transcription\n\n"
            "Options, passed as --yue2-<name> to runo-server:\n"
            "Models:\n"
            "  --models <dir>          Directory scanned for *.gguf (yue2, yue2_vae, sheetsage2), repeatable\n"
            "  --model <file>          Explicit gguf path, repeatable (any kind)\n"
            "  --preload               Load every model at startup instead of on first use\n"
            "  --keep-loaded           Never evict a model to make room for another one\n"
            "  --idle-unload <sec>     Unload every model after this long without a job (default 0, never)\n"
            "  --max-jobs <n>          Results kept in memory (default 32)\n"
            "Runtime:\n"
            "  --device <name>         cpu, Vulkan0, CUDA0... (default: best gpu, vulkan first)\n"
            "  --helper-device <name>  Second card for the vae, sheetsage2 and the audio tokenizer\n"
            "  --ctx <n>               KV cache slots (default 24576)\n"
            "  --kv-type f16|q8_0      KV cache type (default f16)\n"
            "  --ubatch <n>            Prefill batch (default 1024)\n"
            "  --vae-chunk <n>         Latent frames per VAE tile (default from free memory)\n"
            "  --threads <n>           CPU threads\n"
            "  --verbose               Debug logging\n");
}

}  // namespace

int start(int argc, char ** argv, runo::Routes & svr) {
    Args args(argc, argv);
    if (args.has("--help") || args.has("-h") || (!args.has("--models") && !args.has("--model"))) {
        usage();
        return args.has("--help") || args.has("-h") ? 0 : 1;
    }
    log_set_level(args.has("--verbose") ? LogLevel::Debug : LogLevel::Info);
    g_state          = std::make_unique<ServerState>();
    ServerState & st = *g_state;
    log_set_sink([](LogLevel level, const char * line, void * user) { ((LogRing *) user)->push(std::string("[") + log_level_name(level) + "] " + line); }, &st.logs);
    ServiceOptions so;
    so.device        = args.get("--device");
    so.helper_device = args.get("--helper-device");
    so.n_threads   = args.get_int("--threads", 0);
    so.kv_size     = args.get_int("--ctx", 24576);
    so.ubatch      = args.get_int("--ubatch", 1024);
    so.kv_q8       = args.get("--kv-type", "f16") == "q8_0";
    so.vae_chunk   = args.get_int("--vae-chunk", 0);
    so.keep_loaded = args.has("--keep-loaded");
    so.model_dirs  = args.get_all("--models");
    so.model_paths = args.get_all("--model");
    std::string err;
    if (!st.service.init(so, &err)) {
        LOG_ERROR("%s", err.c_str());
        return 1;
    }
    if (st.service.models().empty()) {
        LOG_ERROR("no gguf models found");
        return 1;
    }
    if (args.has("--preload") || args.has("--prewarm")) st.service.preload("");
    runo::memory_register("yue2", [] { return release_idle(); }, [] {
        std::unique_lock<std::shared_mutex> lock(g_state->service.work_mutex(), std::try_to_lock);
        return !lock.owns_lock();
    });
    runo::jobs_register("yue2", [](const std::string & id) {
        auto job = g_state ? g_state->jobs.find(id) : nullptr;
        return job ? job->status_json() : std::string();
    });
    runo::set_yue2_renderer(render_codes);
    const int idle = args.get_int("--idle-unload", 0);
    if (idle > 0) {
        g_quit  = false;
        g_idler = std::thread([idle] {
            uint64_t seen  = g_state->service.uses();
            auto     quiet = std::chrono::steady_clock::now();
            while (!g_quit) {
                std::this_thread::sleep_for(std::chrono::seconds(2));
                const uint64_t uses = g_state->service.uses();
                if (uses != seen) {
                    seen  = uses;
                    quiet = std::chrono::steady_clock::now();
                    continue;
                }
                if (std::chrono::steady_clock::now() - quiet < std::chrono::seconds(idle)) continue;
                // a job still running counts as use, the try lock inside skips it
                if (g_state->service.any_loaded() && release_idle()) LOG_INFO("idle for %d s, models unloaded", idle);
                quiet = std::chrono::steady_clock::now();
            }
        });
    }
    register_routes(svr, st);
    LOG_INFO("yue2 %s ready", st.version.c_str());
    return 0;
}

void stop() {
    if (!g_state) return;
    runo::jobs_unregister("yue2");
    runo::memory_unregister("yue2");
    runo::set_yue2_renderer(nullptr);
    std::unique_lock<std::shared_mutex> bridged(g_bridged);
    g_quit = true;
    if (g_idler.joinable()) g_idler.join();
    log_set_sink(nullptr, nullptr);
    g_state->jobs.stop();
    g_state.reset();
}

}  // namespace yue2::server
