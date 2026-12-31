// studio helpers: tells how close the effects on two vocals sound, POST /studio/effects/listen
#pragma once

#include <httplib.h>

#include <string>

namespace runo::studio {

void   configure(const std::string & models_dir, const std::string & device);
void   add_routes(httplib::Server & svr);
size_t release();

}  // namespace runo::studio
