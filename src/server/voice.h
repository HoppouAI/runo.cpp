// voice conversion: hsvc sings a vocal again with a trained voice, POST /voice/convert
#pragma once

#include <httplib.h>

#include <string>

namespace runo::voice {

void   configure(const std::string & models_dir, const std::string & device);
void   add_routes(httplib::Server & svr);
size_t release();

}  // namespace runo::voice
