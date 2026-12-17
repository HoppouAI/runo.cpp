// each engine hands runo-server a way to read its job status, /jobs/ws streams them to clients
#pragma once

#include <functional>
#include <map>
#include <mutex>
#include <string>

namespace runo {

// returns the job's status json, empty when the engine does not know the id
using JobSource = std::function<std::string(const std::string & id)>;

struct JobHub {
    std::mutex                       mu;
    std::map<std::string, JobSource> engines;
};

inline JobHub & job_hub() {
    static JobHub h;
    return h;
}

inline void jobs_register(const std::string & engine, JobSource fn) {
    std::lock_guard<std::mutex> lock(job_hub().mu);
    job_hub().engines[engine] = std::move(fn);
}

inline void jobs_unregister(const std::string & engine) {
    std::lock_guard<std::mutex> lock(job_hub().mu);
    job_hub().engines.erase(engine);
}

// called under the lock so an engine that unregisters on stop never has its state read while it goes away
inline std::string job_status(const std::string & engine, const std::string & id) {
    std::lock_guard<std::mutex> lock(job_hub().mu);
    auto                        it = job_hub().engines.find(engine);
    return it == job_hub().engines.end() ? "" : it->second(id);
}

}  // namespace runo
