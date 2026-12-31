// turns recordings into notes, POST /studio/notes
#pragma once

#include <httplib.h>

#include <string>

namespace runo::notes {

void   configure(const std::string & models_dir, const std::string & device);
void   add_routes(httplib::Server & svr);
size_t release();

}  // namespace runo::notes
