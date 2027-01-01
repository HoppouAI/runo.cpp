// writes down what is sung or said, POST /words/transcribe
#pragma once

#include <httplib.h>

#include <string>

namespace runo::words {

void   configure(const std::string & device);
void   add_routes(httplib::Server & svr);
size_t release();

}  // namespace runo::words
