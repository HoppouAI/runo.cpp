#pragma once

#include <string>

struct llama_model;
struct llama_adapter_lora;

namespace flash {

// our trainer's lora safetensors or a llama.cpp lora gguf, as an adapter on the loaded looped lm
llama_adapter_lora * load_lora(llama_model * model, const std::string & path, std::string * err);

}  // namespace flash
