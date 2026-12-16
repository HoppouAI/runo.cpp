#include "common/log.h"

#include <cstdio>
#include <mutex>
#include <vector>

namespace yue2 {

namespace {

LogLevel   g_level = LogLevel::Info;
LogSink    g_sink  = nullptr;
void *     g_user  = nullptr;
std::mutex g_mutex;

void stderr_sink(LogLevel level, const char * line, void *) {
    fprintf(stderr, "[%s] %s\n", log_level_name(level), line);
    fflush(stderr);
}

}  // namespace

const char * log_level_name(LogLevel level) {
    switch (level) {
        case LogLevel::Debug: return "debug";
        case LogLevel::Info:  return "info";
        case LogLevel::Warn:  return "warn";
        case LogLevel::Error: return "error";
    }
    return "?";
}

void log_set_level(LogLevel level) {
    g_level = level;
}

void log_set_sink(LogSink sink, void * user) {
    std::lock_guard<std::mutex> lock(g_mutex);
    g_sink = sink;
    g_user = user;
}

void log_vwrite(LogLevel level, const char * fmt, va_list args) {
    if (level < g_level) {
        return;
    }
    char    stack_buf[1024];
    va_list copy;
    va_copy(copy, args);
    int n = vsnprintf(stack_buf, sizeof(stack_buf), fmt, args);
    std::vector<char> heap;
    const char *      line = stack_buf;
    if (n >= (int) sizeof(stack_buf)) {
        heap.resize((size_t) n + 1);
        vsnprintf(heap.data(), heap.size(), fmt, copy);
        line = heap.data();
    }
    va_end(copy);
    std::lock_guard<std::mutex> lock(g_mutex);
    stderr_sink(level, line, nullptr);
    if (g_sink) {
        g_sink(level, line, g_user);
    }
}

void log_write(LogLevel level, const char * fmt, ...) {
    va_list args;
    va_start(args, fmt);
    log_vwrite(level, fmt, args);
    va_end(args);
}

}  // namespace yue2
