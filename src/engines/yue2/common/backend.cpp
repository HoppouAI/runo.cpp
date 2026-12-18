#include "common/backend.h"

#include "common/log.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <thread>

namespace yue2 {

namespace {

Backend                       g_backend;
bool                          g_ready     = false;
int                           g_n_threads = 0;
Backend                       g_helper;
std::string                   g_helper_device;
thread_local const Backend *  t_active = nullptr;

void ggml_log_bridge(enum ggml_log_level level, const char * text, void *) {
    std::string line(text);
    while (!line.empty() && (line.back() == '\n' || line.back() == '\r')) {
        line.pop_back();
    }
    if (line.empty()) {
        return;
    }
    LogLevel mapped = LogLevel::Debug;
    if (level == GGML_LOG_LEVEL_WARN) {
        mapped = LogLevel::Warn;
    } else if (level == GGML_LOG_LEVEL_ERROR) {
        mapped = LogLevel::Error;
    } else if (level == GGML_LOG_LEVEL_INFO) {
        mapped = LogLevel::Info;
    }
    log_write(mapped, "ggml: %s", line.c_str());
}

int physical_cores() {
    int n = (int) std::thread::hardware_concurrency() / 2;
    return n > 0 ? n : 1;
}

ggml_backend_t new_cpu_backend(int n_threads) {
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_t     cpu = dev ? ggml_backend_dev_init(dev, nullptr) : nullptr;
    if (!cpu) {
        cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    }
    if (!cpu) {
        return nullptr;
    }
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    if (reg) {
        auto set_threads = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
        if (set_threads) {
            set_threads(cpu, n_threads);
        }
    }
    return cpu;
}

bool is_cpu_name(const std::string & name) {
    std::string lower = name;
    std::transform(lower.begin(), lower.end(), lower.begin(), ::tolower);
    return lower == "cpu";
}

ggml_backend_t pick_gpu(const std::string & requested, std::string * err) {
    if (!requested.empty() && requested != "auto") {
        if (is_cpu_name(requested)) {
            return nullptr;
        }
        ggml_backend_t be = ggml_backend_init_by_name(requested.c_str(), nullptr);
        if (!be) {
            std::string available;
            for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
                available += std::string(" ") + ggml_backend_dev_name(ggml_backend_dev_get(i));
            }
            if (err) *err = "device '" + requested + "' not found, available:" + available;
        }
        return be;
    }
    // prefer vulkan when several gpu backends were built, it is the cross vendor choice
    for (const char * prefix : { "Vulkan", "CUDA", "ROCm", "Metal", "SYCL" }) {
        for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) {
                continue;
            }
            if (strncmp(ggml_backend_dev_name(dev), prefix, strlen(prefix)) == 0) {
                return ggml_backend_dev_init(dev, nullptr);
            }
        }
    }
    return nullptr;
}

}  // namespace

bool backend_init(const BackendOptions & options, std::string * err) {
    if (g_ready) {
        return true;
    }
    ggml_log_set(ggml_log_bridge, nullptr);
    ggml_backend_load_all();
    std::string requested = options.device;
    if (requested.empty()) {
        const char * env = std::getenv("YUE2_DEVICE");
        if (!env) {
            env = std::getenv("GGML_BACKEND");
        }
        requested = env ? env : "";
    }
    g_n_threads = options.n_threads > 0 ? options.n_threads : physical_cores();
    Backend be;
    be.gpu = pick_gpu(requested, err);
    if (!be.gpu && err && !err->empty()) {
        return false;
    }
    be.cpu = new_cpu_backend(g_n_threads);
    if (!be.cpu) {
        if (err) *err = "failed to initialise the CPU backend";
        if (be.gpu) ggml_backend_free(be.gpu);
        return false;
    }
    g_backend = be;
    g_ready   = true;
    LOG_INFO("backend: %s (cpu threads %d)", be.name().c_str(), g_n_threads);
    return true;
}

bool backend_ready() {
    return g_ready;
}

const Backend & backend() {
    return t_active ? *t_active : g_backend;
}

bool backend_init_helper(const std::string & device, std::string * err) {
    if (g_helper.gpu || device.empty() || device == "auto" || is_cpu_name(device)) return true;
    if (!g_ready) {
        if (err) *err = "the main backend has to start before the helper card";
        return false;
    }
    if (g_backend.gpu && device == ggml_backend_name(g_backend.gpu)) return true;
    ggml_backend_t gpu = ggml_backend_init_by_name(device.c_str(), nullptr);
    if (!gpu) {
        if (err) *err = "helper device '" + device + "' not found";
        return false;
    }
    g_helper.gpu    = gpu;
    g_helper.cpu    = g_backend.cpu;
    g_helper_device = device;
    LOG_INFO("helper card: %s (vae, sheetsage2 and the audio tokenizer)", device.c_str());
    return true;
}

bool backend_has_helper() {
    return g_helper.gpu != nullptr;
}

std::string backend_helper_device() {
    return g_helper_device;
}

HelperScope::HelperScope(bool on) : prev_(t_active) {
    if (on && g_helper.gpu) t_active = &g_helper;
}

HelperScope::~HelperScope() {
    t_active = prev_;
}

void backend_shutdown() {
    if (!g_ready) {
        return;
    }
    if (g_helper.gpu) ggml_backend_free(g_helper.gpu);
    g_helper = {};
    g_helper_device.clear();
    if (g_backend.gpu) {
        ggml_backend_free(g_backend.gpu);
    }
    if (g_backend.cpu) {
        ggml_backend_free(g_backend.cpu);
    }
    g_backend = {};
    g_ready   = false;
}

std::vector<DeviceInfo> backend_devices() {
    ggml_backend_load_all();
    std::vector<DeviceInfo> out;
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        DeviceInfo         info;
        info.name        = ggml_backend_dev_name(dev);
        info.description = ggml_backend_dev_description(dev);
        switch (ggml_backend_dev_type(dev)) {
            case GGML_BACKEND_DEVICE_TYPE_CPU:   info.type = "cpu"; break;
            case GGML_BACKEND_DEVICE_TYPE_GPU:   info.type = "gpu"; break;
            case GGML_BACKEND_DEVICE_TYPE_IGPU:  info.type = "igpu"; break;
            default:                             info.type = "accel"; break;
        }
        ggml_backend_dev_memory(dev, &info.memory_free, &info.memory_total);
        out.push_back(info);
    }
    return out;
}

int backend_n_threads() {
    return g_n_threads > 0 ? g_n_threads : physical_cores();
}

ggml_backend_sched_t backend_new_sched(int max_nodes) {
    const Backend &            be          = backend();
    ggml_backend_t             backends[2] = { be.main(), be.cpu };
    ggml_backend_buffer_type_t bufts[2]    = { ggml_backend_get_default_buffer_type(be.main()), nullptr };
    int                        n           = be.has_gpu() ? 2 : 1;
    if (n == 2) {
        ggml_backend_dev_t         dev  = ggml_backend_get_device(be.gpu);
        ggml_backend_buffer_type_t host = dev ? ggml_backend_dev_host_buffer_type(dev) : nullptr;
        bufts[1]                        = host ? host : ggml_backend_get_default_buffer_type(be.cpu);
    }
    return ggml_backend_sched_new(backends, bufts, n, max_nodes, false, true);
}

void backend_memory(size_t * free_bytes, size_t * total_bytes) {
    *free_bytes  = 0;
    *total_bytes = 0;
    if (!g_ready) {
        return;
    }
    ggml_backend_dev_t dev = ggml_backend_get_device(backend().main());
    if (dev) {
        ggml_backend_dev_memory(dev, free_bytes, total_bytes);
    }
}

}  // namespace yue2
