#pragma once

#include <cstdarg>
#include <string>

namespace yue2 {

enum class LogLevel { Debug = 0, Info = 1, Warn = 2, Error = 3 };

using LogSink = void (*)(LogLevel level, const char * line, void * user);

void log_set_level(LogLevel level);
void log_set_sink(LogSink sink, void * user);
void log_write(LogLevel level, const char * fmt, ...);
void log_vwrite(LogLevel level, const char * fmt, va_list args);
const char * log_level_name(LogLevel level);

}  // namespace yue2

#define LOG_DEBUG(...) ::yue2::log_write(::yue2::LogLevel::Debug, __VA_ARGS__)
#define LOG_INFO(...)  ::yue2::log_write(::yue2::LogLevel::Info, __VA_ARGS__)
#define LOG_WARN(...)  ::yue2::log_write(::yue2::LogLevel::Warn, __VA_ARGS__)
#define LOG_ERROR(...) ::yue2::log_write(::yue2::LogLevel::Error, __VA_ARGS__)
