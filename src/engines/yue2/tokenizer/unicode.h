#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace yue2 {

std::vector<uint32_t> utf8_decode(const std::string & text);
std::string           utf8_encode(const std::vector<uint32_t> & codepoints);
void                  utf8_append(std::string & out, uint32_t cp);

bool unicode_is_letter(uint32_t cp);
bool unicode_is_number(uint32_t cp);
bool unicode_is_whitespace(uint32_t cp);

std::vector<uint32_t> unicode_nfc(const std::vector<uint32_t> & codepoints);
std::string           unicode_nfc(const std::string & text);

}  // namespace yue2
