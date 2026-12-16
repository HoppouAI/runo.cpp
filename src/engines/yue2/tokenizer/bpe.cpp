#include "tokenizer/bpe.h"

#include "tokenizer/unicode.h"

#include <algorithm>
#include <limits>

namespace yue2 {

namespace {

bool base64_decode(const std::string & in, std::string & out) {
    static const std::string chars = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    uint32_t                 acc   = 0;
    int                      bits  = 0;
    out.clear();
    for (char c : in) {
        if (c == '=') {
            break;
        }
        size_t v = chars.find(c);
        if (v == std::string::npos) {
            return false;
        }
        acc = (acc << 6) | (uint32_t) v;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back((char) ((acc >> bits) & 0xFF));
        }
    }
    return true;
}

bool is_crlf(uint32_t cp) {
    return cp == '\r' || cp == '\n';
}

uint32_t lower_ascii(uint32_t cp) {
    return cp >= 'A' && cp <= 'Z' ? cp + 32 : cp;
}

// Length of the contraction branch (?i:'s|'t|'re|'ve|'m|'ll|'d) at position i, or 0.
size_t match_contraction(const std::vector<uint32_t> & cp, size_t i) {
    if (cp[i] != '\'' || i + 1 >= cp.size()) {
        return 0;
    }
    uint32_t a = lower_ascii(cp[i + 1]);
    uint32_t b = i + 2 < cp.size() ? lower_ascii(cp[i + 2]) : 0;
    if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) {
        return 3;
    }
    if (a == 's' || a == 't' || a == 'm' || a == 'd') {
        return 2;
    }
    return 0;
}

size_t letters_from(const std::vector<uint32_t> & cp, size_t i) {
    size_t j = i;
    while (j < cp.size() && unicode_is_letter(cp[j])) {
        j++;
    }
    return j - i;
}

bool is_other(uint32_t c) {
    return !unicode_is_whitespace(c) && !unicode_is_letter(c) && !unicode_is_number(c);
}

}  // namespace

std::vector<std::string> BpeTokenizer::pretokenize(const std::string & text) {
    std::vector<uint32_t>    cp = utf8_decode(text);
    std::vector<std::string> pieces;
    size_t                   i = 0;
    const size_t             n = cp.size();
    while (i < n) {
        size_t len = match_contraction(cp, i);
        if (len == 0) {
            // [^\r\n\p{L}\p{N}]?\p{L}+
            if (!is_crlf(cp[i]) && !unicode_is_letter(cp[i]) && !unicode_is_number(cp[i]) && i + 1 < n && unicode_is_letter(cp[i + 1])) {
                len = 1 + letters_from(cp, i + 1);
            } else if (unicode_is_letter(cp[i])) {
                len = letters_from(cp, i);
            }
        }
        if (len == 0 && unicode_is_number(cp[i])) {
            len = 1;
        }
        if (len == 0) {
            // ?[^\s\p{L}\p{N}]+[\r\n]*
            size_t j = i;
            if (cp[j] == ' ' && j + 1 < n && is_other(cp[j + 1])) {
                j++;
            }
            if (j < n && is_other(cp[j])) {
                while (j < n && is_other(cp[j])) {
                    j++;
                }
                while (j < n && is_crlf(cp[j])) {
                    j++;
                }
                len = j - i;
            }
        }
        if (len == 0 && unicode_is_whitespace(cp[i])) {
            size_t j = i;
            size_t last_crlf = std::numeric_limits<size_t>::max();
            while (j < n && unicode_is_whitespace(cp[j])) {
                if (is_crlf(cp[j])) {
                    last_crlf = j;
                }
                j++;
            }
            if (last_crlf != std::numeric_limits<size_t>::max()) {
                len = last_crlf + 1 - i;  // \s*[\r\n]+
            } else if (j < n && j - i > 1) {
                len = j - i - 1;  // \s+(?!\S)
            } else {
                len = j - i;  // \s+
            }
        }
        if (len == 0) {
            len = 1;
        }
        std::string piece;
        for (size_t k = i; k < i + len; k++) {
            utf8_append(piece, cp[k]);
        }
        pieces.push_back(std::move(piece));
        i += len;
    }
    return pieces;
}

bool BpeTokenizer::load_tiktoken(const std::string & text, std::string * err) {
    ranks_.clear();
    tokens_.clear();
    size_t pos = 0;
    while (pos < text.size()) {
        size_t end = text.find('\n', pos);
        if (end == std::string::npos) {
            end = text.size();
        }
        std::string line = text.substr(pos, end - pos);
        pos              = end + 1;
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (line.empty()) {
            continue;
        }
        size_t space = line.find(' ');
        if (space == std::string::npos) {
            if (err) *err = "malformed tiktoken line";
            return false;
        }
        std::string bytes;
        if (!base64_decode(line.substr(0, space), bytes)) {
            if (err) *err = "bad base64 in tiktoken data";
            return false;
        }
        int32_t rank = std::stoi(line.substr(space + 1));
        if (rank >= (int32_t) tokens_.size()) {
            tokens_.resize((size_t) rank + 1);
        }
        tokens_[(size_t) rank] = bytes;
        ranks_[bytes]          = rank;
    }
    if (tokens_.empty()) {
        if (err) *err = "empty tiktoken vocabulary";
        return false;
    }
    return true;
}

std::vector<int32_t> BpeTokenizer::encode_piece(const std::string & piece) const {
    std::vector<int32_t> out;
    auto whole = ranks_.find(piece);
    if (whole != ranks_.end()) {
        out.push_back(whole->second);
        return out;
    }
    // parts[k] = start offset of part k, sentinel at the end
    std::vector<size_t>  starts(piece.size() + 1);
    std::vector<int32_t> pair_rank(piece.size() + 1, std::numeric_limits<int32_t>::max());
    for (size_t k = 0; k <= piece.size(); k++) {
        starts[k] = k;
    }
    auto rank_of = [&](size_t idx, size_t count) -> int32_t {
        if (idx + 1 >= count - 1) {
            return std::numeric_limits<int32_t>::max();
        }
        auto it = ranks_.find(piece.substr(starts[idx], starts[idx + 2] - starts[idx]));
        return it == ranks_.end() ? std::numeric_limits<int32_t>::max() : it->second;
    };
    size_t count = starts.size();
    for (size_t k = 0; k < count; k++) {
        pair_rank[k] = rank_of(k, count);
    }
    while (count > 2) {
        size_t  best      = 0;
        int32_t best_rank = std::numeric_limits<int32_t>::max();
        for (size_t k = 0; k + 1 < count; k++) {
            if (pair_rank[k] < best_rank) {
                best_rank = pair_rank[k];
                best      = k;
            }
        }
        if (best_rank == std::numeric_limits<int32_t>::max()) {
            break;
        }
        starts.erase(starts.begin() + (long) best + 1);
        pair_rank.erase(pair_rank.begin() + (long) best + 1);
        count--;
        pair_rank[best] = rank_of(best, count);
        if (best > 0) {
            pair_rank[best - 1] = rank_of(best - 1, count);
        }
    }
    for (size_t k = 0; k + 1 < count; k++) {
        auto it = ranks_.find(piece.substr(starts[k], starts[k + 1] - starts[k]));
        out.push_back(it == ranks_.end() ? 0 : it->second);
    }
    return out;
}

std::vector<int32_t> BpeTokenizer::encode(const std::string & text) const {
    std::vector<int32_t> out;
    for (const std::string & piece : pretokenize(unicode_nfc(text))) {
        std::vector<int32_t> ids = encode_piece(piece);
        out.insert(out.end(), ids.begin(), ids.end());
    }
    return out;
}

std::string BpeTokenizer::token_bytes(int32_t id) const {
    if (id >= 0 && (size_t) id < tokens_.size()) {
        return tokens_[(size_t) id];
    }
    auto it = specials_.find(id);
    return it == specials_.end() ? std::string() : it->second;
}

std::string BpeTokenizer::decode(const std::vector<int32_t> & ids) const {
    std::string out;
    for (int32_t id : ids) {
        out += token_bytes(id);
    }
    // replace invalid utf8 the way python errors="replace" does
    return utf8_encode(utf8_decode(out));
}

}  // namespace yue2
