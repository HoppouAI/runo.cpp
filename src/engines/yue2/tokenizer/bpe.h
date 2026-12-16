#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace yue2 {

// tiktoken style byte level BPE with the Qwen pretokenizer pattern.
class BpeTokenizer {
  public:
    bool load_tiktoken(const std::string & text, std::string * err);

    std::vector<int32_t> encode(const std::string & text) const;
    std::string          decode(const std::vector<int32_t> & ids) const;
    std::string          token_bytes(int32_t id) const;
    int32_t              n_ordinary() const { return (int32_t) tokens_.size(); }
    void                 add_special(int32_t id, const std::string & text) { specials_[id] = text; }

    static std::vector<std::string> pretokenize(const std::string & text);

  private:
    std::vector<int32_t>                     encode_piece(const std::string & piece) const;
    std::unordered_map<std::string, int32_t> ranks_;
    std::vector<std::string>                 tokens_;
    std::unordered_map<int32_t, std::string> specials_;
};

}  // namespace yue2
