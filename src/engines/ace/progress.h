#pragma once

// optional live progress hook, a host sets these instead of scraping the log
typedef void (*ace_progress_fn)(const char * phase, int step, int total, const char * detail, void * user);
typedef void (*ace_seed_fn)(long long seed, void * user);

inline ace_progress_fn g_ace_progress_fn   = nullptr;
inline ace_seed_fn     g_ace_seed_fn       = nullptr;
inline void *          g_ace_progress_user = nullptr;

inline void ace_progress(const char * phase, int step = 0, int total = 0, const char * detail = "") {
    if (g_ace_progress_fn) {
        g_ace_progress_fn(phase, step, total, detail, g_ace_progress_user);
    }
}

inline void ace_progress_seed(long long seed) {
    if (g_ace_seed_fn) {
        g_ace_seed_fn(seed, g_ace_progress_user);
    }
}
