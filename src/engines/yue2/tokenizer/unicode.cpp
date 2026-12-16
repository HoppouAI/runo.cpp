#include "tokenizer/unicode.h"

#include "tokenizer/unicode_data.h"

#include <algorithm>
#include <unordered_map>

namespace yue2 {

namespace {

bool in_ranges(const uint32_t (*ranges)[2], size_t count, uint32_t cp) {
    size_t lo = 0, hi = count;
    while (lo < hi) {
        size_t mid = (lo + hi) / 2;
        if (cp < ranges[mid][0]) {
            hi = mid;
        } else if (cp > ranges[mid][1]) {
            lo = mid + 1;
        } else {
            return true;
        }
    }
    return false;
}

constexpr uint32_t kHangulBase  = 0xAC00;
constexpr uint32_t kHangulLBase = 0x1100;
constexpr uint32_t kHangulVBase = 0x1161;
constexpr uint32_t kHangulTBase = 0x11A7;
constexpr uint32_t kHangulTCount = 28;
constexpr uint32_t kHangulNCount = 21 * 28;
constexpr uint32_t kHangulSCount = 19 * kHangulNCount;

struct NfcTables {
    std::unordered_map<uint32_t, std::pair<uint32_t, uint32_t>> decomp;
    std::unordered_map<uint32_t, uint8_t>                      ccc;
    std::unordered_map<uint64_t, uint32_t>                     comp;

    NfcTables() {
        for (size_t i = 0; i < kDecompositions_count; i++) {
            decomp[kDecompositions[i][0]] = { kDecompositions[i][1], kDecompositions[i][2] };
        }
        for (size_t i = 0; i < kCombiningClasses_count; i++) {
            ccc[kCombiningClasses[i][0]] = (uint8_t) kCombiningClasses[i][1];
        }
        for (size_t i = 0; i < kCompositions_count; i++) {
            comp[((uint64_t) kCompositions[i][0] << 32) | kCompositions[i][1]] = kCompositions[i][2];
        }
    }

    uint8_t combining(uint32_t cp) const {
        auto it = ccc.find(cp);
        return it == ccc.end() ? 0 : it->second;
    }
};

const NfcTables & nfc_tables() {
    static NfcTables tables;
    return tables;
}

void decompose(const NfcTables & t, uint32_t cp, std::vector<uint32_t> & out) {
    if (cp >= kHangulBase && cp < kHangulBase + kHangulSCount) {
        uint32_t index = cp - kHangulBase;
        out.push_back(kHangulLBase + index / kHangulNCount);
        out.push_back(kHangulVBase + (index % kHangulNCount) / kHangulTCount);
        uint32_t trailing = index % kHangulTCount;
        if (trailing) {
            out.push_back(kHangulTBase + trailing);
        }
        return;
    }
    auto it = t.decomp.find(cp);
    if (it == t.decomp.end()) {
        out.push_back(cp);
        return;
    }
    decompose(t, it->second.first, out);
    if (it->second.second) {
        decompose(t, it->second.second, out);
    }
}

}  // namespace

std::vector<uint32_t> utf8_decode(const std::string & text) {
    std::vector<uint32_t> out;
    out.reserve(text.size());
    size_t i = 0;
    while (i < text.size()) {
        unsigned char c = (unsigned char) text[i];
        uint32_t      cp;
        int           extra;
        if (c < 0x80) {
            cp = c;
            extra = 0;
        } else if ((c & 0xE0) == 0xC0) {
            cp = c & 0x1F;
            extra = 1;
        } else if ((c & 0xF0) == 0xE0) {
            cp = c & 0x0F;
            extra = 2;
        } else if ((c & 0xF8) == 0xF0) {
            cp = c & 0x07;
            extra = 3;
        } else {
            out.push_back(0xFFFD);
            i++;
            continue;
        }
        if (i + extra >= text.size() + (extra ? 0 : 1)) {
            out.push_back(0xFFFD);
            break;
        }
        bool ok = true;
        for (int k = 1; k <= extra; k++) {
            unsigned char cc = (unsigned char) text[i + k];
            if ((cc & 0xC0) != 0x80) {
                ok = false;
                break;
            }
            cp = (cp << 6) | (cc & 0x3F);
        }
        if (!ok) {
            out.push_back(0xFFFD);
            i++;
            continue;
        }
        out.push_back(cp);
        i += extra + 1;
    }
    return out;
}

void utf8_append(std::string & out, uint32_t cp) {
    if (cp < 0x80) {
        out.push_back((char) cp);
    } else if (cp < 0x800) {
        out.push_back((char) (0xC0 | (cp >> 6)));
        out.push_back((char) (0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out.push_back((char) (0xE0 | (cp >> 12)));
        out.push_back((char) (0x80 | ((cp >> 6) & 0x3F)));
        out.push_back((char) (0x80 | (cp & 0x3F)));
    } else {
        out.push_back((char) (0xF0 | (cp >> 18)));
        out.push_back((char) (0x80 | ((cp >> 12) & 0x3F)));
        out.push_back((char) (0x80 | ((cp >> 6) & 0x3F)));
        out.push_back((char) (0x80 | (cp & 0x3F)));
    }
}

std::string utf8_encode(const std::vector<uint32_t> & codepoints) {
    std::string out;
    out.reserve(codepoints.size());
    for (uint32_t cp : codepoints) {
        utf8_append(out, cp);
    }
    return out;
}

bool unicode_is_letter(uint32_t cp) {
    return in_ranges(kLetterRanges, kLetterRanges_count, cp);
}

bool unicode_is_number(uint32_t cp) {
    return in_ranges(kNumberRanges, kNumberRanges_count, cp);
}

bool unicode_is_whitespace(uint32_t cp) {
    switch (cp) {
        case 0x09: case 0x0A: case 0x0B: case 0x0C: case 0x0D: case 0x20: case 0x85: case 0xA0:
        case 0x1680: case 0x2028: case 0x2029: case 0x202F: case 0x205F: case 0x3000:
            return true;
        default:
            return cp >= 0x2000 && cp <= 0x200A;
    }
}

std::vector<uint32_t> unicode_nfc(const std::vector<uint32_t> & codepoints) {
    bool ascii = std::all_of(codepoints.begin(), codepoints.end(), [](uint32_t cp) { return cp < 0x80; });
    if (ascii) {
        return codepoints;
    }
    const NfcTables &     t = nfc_tables();
    std::vector<uint32_t> decomposed;
    decomposed.reserve(codepoints.size() + 8);
    for (uint32_t cp : codepoints) {
        decompose(t, cp, decomposed);
    }
    // canonical ordering: stable sort each run of non starters by combining class
    for (size_t i = 0; i < decomposed.size();) {
        if (t.combining(decomposed[i]) == 0) {
            i++;
            continue;
        }
        size_t j = i;
        while (j < decomposed.size() && t.combining(decomposed[j]) != 0) {
            j++;
        }
        std::stable_sort(decomposed.begin() + (long) i, decomposed.begin() + (long) j,
                         [&](uint32_t a, uint32_t b) { return t.combining(a) < t.combining(b); });
        i = j;
    }
    std::vector<uint32_t> out;
    out.reserve(decomposed.size());
    int starter  = -1;
    int last_ccc = 0;
    for (uint32_t cp : decomposed) {
        uint8_t ccc = t.combining(cp);
        if (starter >= 0) {
            bool adjacent = (int) out.size() - 1 == starter;
            bool blocked  = !adjacent && (last_ccc == 0 || last_ccc >= (int) ccc);
            if (!blocked) {
                uint32_t s        = out[(size_t) starter];
                uint32_t composed = 0;
                if (s >= kHangulLBase && s < kHangulLBase + 19 && cp >= kHangulVBase && cp < kHangulVBase + 21) {
                    composed = kHangulBase + ((s - kHangulLBase) * 21 + (cp - kHangulVBase)) * kHangulTCount;
                } else if (s >= kHangulBase && s < kHangulBase + kHangulSCount && (s - kHangulBase) % kHangulTCount == 0 &&
                           cp > kHangulTBase && cp < kHangulTBase + kHangulTCount) {
                    composed = s + (cp - kHangulTBase);
                } else {
                    auto it = t.comp.find(((uint64_t) s << 32) | cp);
                    if (it != t.comp.end()) {
                        composed = it->second;
                    }
                }
                if (composed) {
                    out[(size_t) starter] = composed;
                    continue;
                }
            }
        }
        if (ccc == 0) {
            starter = (int) out.size();
        }
        last_ccc = ccc;
        out.push_back(cp);
    }
    return out;
}

std::string unicode_nfc(const std::string & text) {
    return utf8_encode(unicode_nfc(utf8_decode(text)));
}

}  // namespace yue2
