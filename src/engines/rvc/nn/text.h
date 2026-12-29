// {} filled in left to right, gcc 11 has no std::format
#pragma once

#include <cstddef>
#include <string>
#include <string_view>

namespace rvc {

inline std::string to_text(const std::string & v) { return v; }
inline std::string to_text(const char * v) { return v; }
template <class T> std::string to_text(const T & v) { return std::to_string(v); }

template <class... A>
std::string text(std::string_view form, const A &... args) {
    const std::string values[] = {to_text(args)...};
    std::string out;
    size_t next = 0;
    for (size_t i = 0; i < form.size(); ++i) {
        if (form[i] == '{' && i + 1 < form.size() && form[i + 1] == '}' && next < sizeof...(A)) {
            out += values[next++];
            ++i;
        } else {
            out += form[i];
        }
    }
    return out;
}

}
