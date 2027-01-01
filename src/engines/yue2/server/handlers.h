#pragma once

#include "server/jobs.h"
#include "service/service.h"

#include "httplib/httplib.h"
#include "../../../server/routes.h"

namespace yue2::server {

struct ServerState {
    Service    service;
    JobQueue   jobs;
    LogRing    logs;
    std::string webui_gz;    // empty when the ui was not embedded
    std::string webui_file;  // dev override, served uncompressed from disk on every request
    std::string version = "0.10.0";
};

void register_routes(runo::Routes & svr, ServerState & state);

int  start(int argc, char ** argv, runo::Routes & svr);
void stop();

}  // namespace yue2::server
