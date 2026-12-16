#pragma once

#include "sheetsage/notation.h"

#include <string>
#include <vector>

namespace yue2::sheetsage {

int                   pitch_class(const std::string & name);
std::string           normalize_key_name(const std::string & key);
std::string           correct_chord_spelling(const std::string & label, const std::string & key_name);
std::vector<Interval> correct_chord_rows(std::vector<Interval> chords, const std::vector<Interval> & keys);

}  // namespace yue2::sheetsage
