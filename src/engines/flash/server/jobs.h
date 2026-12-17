#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace flash::server {

enum class JobStatus { Queued, Running, Done, Failed, Cancelled };

const char * job_status_name(JobStatus s);

struct Job {
    std::string            id;
    std::string            kind;
    std::atomic<JobStatus> status{ JobStatus::Queued };
    std::atomic<bool>      cancel{ false };
    std::string            result_body;
    std::string            result_mime;
    std::string            error;
    std::mutex             progress_mutex;
    std::string            progress_stage;
    int                    progress_done  = 0;
    int                    progress_total = 0;
    int                    progress_clip  = 0;
    int                    progress_clips = 0;
    double                 created        = 0.0;
    double                 started        = 0.0;  // steady clock, set when the worker picks the job up
    double                 stage_started  = 0.0;
    struct StageTime {
        std::string stage;
        int         done    = 0;
        double      seconds = 0.0;
    };
    std::vector<StageTime> stage_history;
    std::deque<std::pair<double, int>> recent;  // (time, done) of the current stage, for a rate over the last few seconds
    std::string            plan_abc;
    std::mutex               stream_mutex;
    std::vector<std::string> stream_chunks;  // wav pieces of a streamed song, in order
    double                   stream_seconds = 0.0;
    std::vector<std::string> clip_results;  // multipart bodies of batch clips that already finished
    std::string              clip_mime;

    void start();
    void add_chunk(std::string wav, double seconds);
    bool chunk(size_t index, std::string & out);
    void add_clip(std::string body, std::string mime);
    bool clip(size_t index, std::string & out, std::string & mime);

    void set_progress(const std::string & stage, int done, int total);
    void set_clip(int clip, int clips);
    void set_plan(const std::string & abc);
    void finish(std::string body, std::string mime);
    void fail(const std::string & message);
    bool        active() const;
    std::string status_json(int queue_position = 0);
};

// FIFO of GPU work, jobs of one group run side by side up to the parallel limit, everything else runs alone
class JobQueue {
  public:
    explicit JobQueue(size_t max_jobs = 32);
    ~JobQueue();

    std::shared_ptr<Job> create(const std::string & kind);
    std::shared_ptr<Job> find(const std::string & id);
    int                  position(const std::string & id);  // 1 for the next job to start, 0 once it runs
    void                 push(std::shared_ptr<Job> job, std::function<void(Job &)> fn, const std::string & group = "");
    void                 set_parallel(int n);
    void                 stop();
    size_t               pending();

  private:
    struct Item {
        std::shared_ptr<Job>       job;
        std::function<void(Job &)> fn;
        std::string                group;
    };
    void worker();
    bool can_start() const;

    size_t                                                max_jobs_;
    std::mutex                                            jobs_mutex_;
    std::unordered_map<std::string, std::shared_ptr<Job>> jobs_;
    std::deque<std::string>                               order_;
    std::mutex                                            work_mutex_;
    std::condition_variable                               work_cv_;
    std::deque<Item>                                      work_;
    int                                                   running_  = 0;
    int                                                   parallel_ = 1;
    std::string                                           running_group_;
    bool                                                  stop_ = false;
    std::thread                                           thread_;
};

// ring buffer of log lines served over sse
class LogRing {
  public:
    void                 push(const std::string & line);
    uint64_t             seq();
    std::string          line(uint64_t index);
    bool                 wait(uint64_t cursor, int millis);
    static const size_t  SIZE = 512;

  private:
    std::mutex              mutex_;
    std::condition_variable cv_;
    std::string             ring_[SIZE];
    uint64_t                seq_ = 0;
};

}  // namespace flash::server
