#pragma once

#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

// Tiny flag parser shared by the command line tools.
class Args {
  public:
    Args(int argc, char ** argv) {
        for (int i = 1; i < argc; i++) {
            args_.emplace_back(argv[i]);
        }
    }

    bool has(const char * flag) const {
        for (const std::string & a : args_) {
            if (a == flag) {
                return true;
            }
        }
        return false;
    }

    std::string get(const char * flag, const std::string & fallback = "") const {
        for (size_t i = 0; i + 1 < args_.size(); i++) {
            if (args_[i] == flag) {
                return args_[i + 1];
            }
        }
        return fallback;
    }

    int get_int(const char * flag, int fallback) const {
        std::string v = get(flag);
        return v.empty() ? fallback : atoi(v.c_str());
    }

    float get_float(const char * flag, float fallback) const {
        std::string v = get(flag);
        return v.empty() ? fallback : (float) atof(v.c_str());
    }

    std::vector<std::string> get_all(const char * flag) const {
        std::vector<std::string> out;
        for (size_t i = 0; i + 1 < args_.size(); i++) {
            if (args_[i] == flag) {
                out.push_back(args_[i + 1]);
            }
        }
        return out;
    }

    const std::vector<std::string> & all() const { return args_; }

  private:
    std::vector<std::string> args_;
};
