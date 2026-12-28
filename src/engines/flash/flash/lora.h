#pragma once

#include "flash/safetensors.h"

#include <string>
#include <vector>

struct llama_model;
struct llama_adapter_lora;

namespace flash {

// one weight of the lm by its gguf name with the lora halves for it, the strength is already in b
struct LoraWeight {
    std::string name;
    Matrix      a, b;
};

// our trainer's or a peft lora safetensors, throws when it does not fit the composer
std::vector<LoraWeight> read_lora(const llama_model * model, const std::string & path);

// a lora safetensors or a llama.cpp lora gguf, as an adapter on the loaded looped lm
llama_adapter_lora * load_lora(llama_model * model, const std::string & path, std::string * err);

}  // namespace flash
