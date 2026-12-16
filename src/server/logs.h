// stderr capture shared by every engine, feeds the terminal and a ring that /logs streams
#pragma once

#include <httplib.h>

namespace runo {

void logs_start();
void logs_stop();
void logs_handler(const httplib::Request & req, httplib::Response & res);

}  // namespace runo
