#include "yue2/prompt.h"

#include <algorithm>

namespace yue2 {

bool abc_ids_are_text(const std::vector<int32_t> & ids) {
    return std::all_of(ids.begin(), ids.end(), [](int32_t id) { return id >= 0 && id < proto::EOD; });
}

std::vector<int32_t> prompt_prefix(const SongRequest & request, const BpeTokenizer & tokenizer, const std::vector<int32_t> * abc_ids) {
    std::vector<int32_t> base{ proto::EOD };
    std::vector<int32_t> text = tokenizer.encode(request.prompt_text());
    base.insert(base.end(), text.begin(), text.end());
    if (request.cot == proto::Cot::Off) {
        base.insert(base.end(), { proto::ABC_START, proto::ABC_END, proto::MUSIC_START });
        return base;
    }
    std::vector<int32_t> abc;
    if (abc_ids) {
        abc = *abc_ids;
    } else if (request.has_abc) {
        abc = tokenizer.encode(request.abc);
    } else {
        base.push_back(proto::ABC_START);
        return base;
    }
    base.push_back(proto::ABC_START);
    base.insert(base.end(), abc.begin(), abc.end());
    base.insert(base.end(), { proto::ABC_END, proto::MUSIC_START });
    return base;
}

std::vector<int32_t> negative_prefix(const SongRequest & request, const BpeTokenizer & tokenizer, const std::vector<int32_t> & abc_ids) {
    std::vector<int32_t> base{ proto::EOD };
    std::vector<int32_t> text = tokenizer.encode(proto::instruction(request.cot));
    base.insert(base.end(), text.begin(), text.end());
    if (request.cot == proto::Cot::Off) {
        base.push_back(proto::MUSIC_START);
        return base;
    }
    base.push_back(proto::ABC_START);
    base.insert(base.end(), abc_ids.begin(), abc_ids.end());
    base.insert(base.end(), { proto::ABC_END, proto::MUSIC_START });
    return base;
}

std::vector<std::pair<int, int>> chunk_ranges(int frames, int prefix_tokens, int context) {
    std::vector<std::pair<int, int>> out;
    int size = std::min((context - prefix_tokens - 3) / 2, proto::CONTEXT);
    if (frames < 1 || size < 1) {
        return out;
    }
    for (int a = 0; a < frames; a += size) {
        out.emplace_back(a, std::min(a + size, frames));
    }
    return out;
}

}  // namespace yue2
