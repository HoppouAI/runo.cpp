#pragma once

#include "tokenizer/bpe.h"
#include "yue2/protocol.h"

#include <cstdint>
#include <utility>
#include <vector>

namespace yue2 {

std::vector<int32_t> prompt_prefix(const SongRequest & request, const BpeTokenizer & tokenizer, const std::vector<int32_t> * abc_ids);
std::vector<int32_t> negative_prefix(const SongRequest & request, const BpeTokenizer & tokenizer, const std::vector<int32_t> & abc_ids);
std::vector<std::pair<int, int>> chunk_ranges(int frames, int prefix_tokens, int context);
bool abc_ids_are_text(const std::vector<int32_t> & ids);

}  // namespace yue2
