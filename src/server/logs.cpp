#include "logs.h"

#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>

#ifdef _WIN32
#    include <fcntl.h>
#    include <io.h>
#    define fd_dup   _dup
#    define fd_dup2  _dup2
#    define fd_close _close
#    define fd_read(fd, buf, n)  _read(fd, buf, (unsigned) (n))
#    define fd_write(fd, buf, n) _write(fd, buf, (unsigned) (n))
#    ifndef STDERR_FILENO
#        define STDERR_FILENO 2
#    endif
static int fd_pipe(int fds[2]) {
    return _pipe(fds, 1 << 16, _O_BINARY);
}
#else
#    include <unistd.h>
#    define fd_dup   dup
#    define fd_dup2  dup2
#    define fd_close close
#    define fd_read  read
#    define fd_write write
static int fd_pipe(int fds[2]) {
    return pipe(fds);
}
#endif

namespace runo {

namespace {

constexpr size_t RING = 1024;

std::mutex              mtx;
std::condition_variable cv;
std::string             ring[RING];
uint64_t                seq       = 0;
int                     real_fd   = -1;
int                     read_fd   = -1;
bool                    stopping  = false;
std::thread             reader;

void push_line(std::string line) {
    std::lock_guard<std::mutex> lock(mtx);
    ring[seq % RING] = std::move(line);
    seq++;
    cv.notify_all();
}

void reader_main() {
    char        buf[4096];
    std::string partial;
    for (;;) {
        const int n = (int) fd_read(read_fd, buf, sizeof(buf));
        if (n <= 0) break;
        partial.append(buf, (size_t) n);
        size_t pos;
        while ((pos = partial.find('\n')) != std::string::npos) {
            // whole lines only, msvc's unbuffered stderr writes one fprintf in several pieces
            fd_write(real_fd, partial.data(), pos + 1);
            std::string line = partial.substr(0, pos);
            if (!line.empty() && line.back() == '\r') line.pop_back();
            push_line(std::move(line));
            partial.erase(0, pos + 1);
        }
    }
    if (!partial.empty()) {
        fd_write(real_fd, partial.data(), partial.size());
        push_line(std::move(partial));
    }
    fd_close(read_fd);
}

std::string escape(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        if (c == '\\' || c == '"') {
            out += '\\';
            out += c;
        } else if ((unsigned char) c < 0x20) {
            out += ' ';
        } else {
            out += c;
        }
    }
    return out;
}

}  // namespace

void logs_start() {
    if (real_fd >= 0) return;
    fflush(stderr);
    real_fd = fd_dup(STDERR_FILENO);
    int fds[2];
    if (fd_pipe(fds) != 0) {
        fd_close(real_fd);
        real_fd = -1;
        return;
    }
    read_fd = fds[0];
    fd_dup2(fds[1], STDERR_FILENO);
    fd_close(fds[1]);
    setvbuf(stderr, nullptr, _IONBF, 0);
    reader = std::thread(reader_main);
}

void logs_stop() {
    if (real_fd < 0) return;
    fflush(stderr);
    fd_dup2(real_fd, STDERR_FILENO);
    {
        std::lock_guard<std::mutex> lock(mtx);
        stopping = true;
    }
    cv.notify_all();
    if (reader.joinable()) reader.join();
    fd_close(real_fd);
    real_fd = -1;
}

// sse, the backlog first and then new lines as they come
void logs_handler(const httplib::Request &, httplib::Response & res) {
    res.set_header("Cache-Control", "no-cache");
    res.set_header("X-Accel-Buffering", "no");
    res.set_chunked_content_provider("text/event-stream", [cursor = uint64_t(0), init = false](size_t, httplib::DataSink & sink) mutable -> bool {
        std::unique_lock<std::mutex> lock(mtx);
        if (!init) {
            cursor = seq > RING ? seq - RING : 0;
            init   = true;
        }
        if (cursor == seq) {
            cv.wait_for(lock, std::chrono::seconds(15), [&] { return cursor != seq || stopping; });
        }
        if (stopping) return false;
        std::string out;
        if (cursor == seq) {
            out = ": keepalive\n\n";
        }
        if (seq - cursor > RING) cursor = seq - RING;
        for (; cursor < seq; cursor++) {
            out += "data: \"" + escape(ring[cursor % RING]) + "\"\n\n";
        }
        lock.unlock();
        return sink.write(out.data(), out.size());
    });
}

}  // namespace runo
