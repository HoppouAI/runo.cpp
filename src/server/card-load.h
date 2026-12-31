// tells whether another card has nothing to do right now, programs outside runo count too
#pragma once

#include "ggml-backend.h"
#include "memory.h"

#include <chrono>
#include <string>
#include <thread>

#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace runo {

// nvidia's own load number from the driver library, only looked up when a card is asked about
struct CardMeter {
    struct Rates {
        unsigned int gpu, memory;
    };
    int (*find)(const char *, void **) = nullptr;
    int (*rates)(void *, Rates *)      = nullptr;

    CardMeter() {
#ifdef _WIN32
        HMODULE lib = LoadLibraryExA("nvml.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
        auto    get = [&](const char * name) { return lib ? (void *) GetProcAddress(lib, name) : nullptr; };
#else
        void * lib = dlopen("libnvidia-ml.so.1", RTLD_LAZY | RTLD_LOCAL);
        auto   get = [&](const char * name) { return lib ? dlsym(lib, name) : nullptr; };
#endif
        const auto init = (int (*)()) get("nvmlInit_v2");
        if (!init || init() != 0) return;
        find  = (int (*)(const char *, void **)) get("nvmlDeviceGetHandleByPciBusId_v2");
        rates = (int (*)(void *, Rates *)) get("nvmlDeviceGetUtilizationRates");
    }
};

inline ggml_backend_dev_t card_named(const std::string & device) {
    ggml_backend_load_all();
    ggml_backend_dev_t dev = device.empty() ? nullptr : ggml_backend_dev_by_name(device.c_str());
    return dev && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU ? dev : nullptr;
}

// percent of the last moment the card was working, -1 when nobody can say
inline int card_load(ggml_backend_dev_t dev) {
    static CardMeter             meter;
    ggml_backend_dev_props props = {};
    ggml_backend_dev_get_props(dev, &props);
    void *           card = nullptr;
    CardMeter::Rates now  = {};
    if (!meter.find || !meter.rates || !props.device_id || meter.find(props.device_id, &card) != 0 || meter.rates(card, &now) != 0) return -1;
    return (int) now.gpu;
}

// the number trails by up to a second, so a card that just finished gets a moment to calm down
inline bool card_calm(ggml_backend_dev_t dev) {
    for (int tries = 0; tries < 6; tries++) {
        if (tries) std::this_thread::sleep_for(std::chrono::milliseconds(250));
        if (card_load(dev) < 25) return true;
    }
    return false;
}

}  // namespace runo
