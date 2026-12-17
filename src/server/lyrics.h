// lyrics aligner: w2v-bert lyrics ctc places each lyric line on the audio, POST /lyrics/align
#pragma once

#include <httplib.h>

#include <string>

namespace runo::lyrics {

void   configure(const std::string & model_path, const std::string & device);
void   add_routes(httplib::Server & svr);
size_t release();

}  // namespace runo::lyrics
