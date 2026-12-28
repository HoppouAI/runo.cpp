#pragma once

#include "flash/lora.h"

#include <cstddef>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace flash {

// adds a lora into the loaded lm's weights so sampling costs the same as without one, always from the originals in the gguf
class Blend {
  public:
    bool apply(llama_model * model, const std::string & gguf, const std::vector<LoraWeight> & lora, float scale, std::string * err);
    bool restore(llama_model * model, const std::string & gguf, std::string * err);
    bool active() const { return !touched.empty(); }
    void forget() { touched.clear(); }  // the weights are gone

  private:
    struct Place {
        size_t offset = 0, bytes = 0;
        int    type = 0;
    };
    bool open(const std::string & gguf, std::string * err);

    std::string                  file;
    std::map<std::string, Place> places;
    std::set<std::string>        touched;
};

}  // namespace flash
