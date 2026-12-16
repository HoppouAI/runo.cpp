#pragma once

#include "flash/lm.h"

#include <functional>
#include <map>
#include <string>
#include <vector>

namespace flash {

struct DescribeRequest {
    std::vector<int> codes;            // music tokens 0..32767, 25 a second, from the start of the song
    std::string      lyrics;           // optional, helps the language pick
    double           window   = 40;    // seconds of codes each candidate is scored on
    int              captions = 4;     // captions sampled with the song in the reference slot
    double           lean     = 2.0;   // reference guidance while those captions are written, 1 is off
    uint64_t         seed     = 0;
    std::string      user     = "caption";  // what the scored user turn holds: caption (plus lyrics) or none
};

struct DescribeTry {
    std::string field, value;
    double      score = 0;
};

struct DescribeResult {
    std::string                        plan;
    std::map<std::string, std::string> metadata;
    double                             score   = 0;  // mean log probability per scored code
    int                                passes  = 0;
    double                             seconds = 0;
    std::vector<DescribeTry>           tried;
};

using DescribeProgress = std::function<void(const std::string & stage, int done, int total)>;

// codes to plan: the plan under which flash finds the real codes least surprising
DescribeResult describe(Lm & lm, const DescribeRequest & req, const DescribeProgress & progress, const CancelFn & cancelled);

}  // namespace flash
