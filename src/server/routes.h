// route table an engine fills on start, the front server hands it the requests under the engine's prefix
#pragma once

#include <httplib.h>

#include <map>
#include <string>
#include <utility>

namespace runo {

class Routes {
  public:
    using Handler = httplib::Server::Handler;

    Routes & Get(const std::string & path, Handler h) { return add("GET", path, std::move(h)); }

    Routes & Post(const std::string & path, Handler h) { return add("POST", path, std::move(h)); }

    Routes & Put(const std::string & path, Handler h) { return add("PUT", path, std::move(h)); }

    Routes & Delete(const std::string & path, Handler h) { return add("DELETE", path, std::move(h)); }

    const Handler * find(const std::string & method, const std::string & path) const {
        auto it = table_.find({ method == "HEAD" ? std::string("GET") : method, path });
        return it == table_.end() ? nullptr : &it->second;
    }

    void clear() { table_.clear(); }

  private:
    Routes & add(const char * method, const std::string & path, Handler h) {
        table_[{ method, path }] = std::move(h);
        return *this;
    }

    std::map<std::pair<std::string, std::string>, Handler> table_;
};

}  // namespace runo
