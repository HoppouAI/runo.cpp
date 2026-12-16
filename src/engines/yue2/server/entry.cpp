#include "common/log.h"
#include "server/handlers.h"

#include <cstdio>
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

void usage() {
    fprintf(stderr,
            "yue2: YuE2 song generation and SheetSage2 transcription\n\n"
            "Options, passed as --yue2-<name> to runo-server:\n"
            "Models:\n"
            "  --models <dir>          Directory scanned for *.gguf (yue2, yue2_vae, sheetsage2), repeatable\n"
            "  --model <file>          Explicit gguf path, repeatable (any kind)\n"
            "  --preload               Load every model at startup instead of on first use\n"
            "  --keep-loaded           Never evict a model to make room for another one\n"
            "  --max-jobs <n>          Results kept in memory (default 32)\n"
            "Runtime:\n"
            "  --device <name>         cpu, Vulkan0, CUDA0... (default: best gpu, vulkan first)\n"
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
    so.device      = args.get("--device");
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
    if (args.has("--preload")) st.service.preload("");
    register_routes(svr, st);
    LOG_INFO("yue2 %s ready", st.version.c_str());
    return 0;
}

void stop() {
    if (!g_state) return;
    log_set_sink(nullptr, nullptr);
    g_state->jobs.stop();
    g_state.reset();
}

}  // namespace yue2::server
