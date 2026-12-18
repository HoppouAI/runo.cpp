#include "server/jobs.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <random>
#include <thread>

namespace flash::server {

const char * job_status_name(JobStatus s) {
    switch (s) {
        case JobStatus::Queued:    return "queued";
        case JobStatus::Running:   return "running";
        case JobStatus::Done:      return "done";
        case JobStatus::Failed:    return "failed";
        case JobStatus::Cancelled: return "cancelled";
    }
    return "unknown";
}

namespace {

double steady_seconds() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

const char * stage_unit(const std::string & stage) {
    if (stage == "plan" || stage == "abc" || stage == "music") return "tokens";
    if (stage == "render") return "frames";
    return "";
}

double rate_of(int done, double seconds) {
    return seconds > 0.05 && done > 0 ? done / seconds : 0.0;
}

constexpr double RATE_WINDOW = 3.0;

}  // namespace

void Job::start() {
    std::lock_guard<std::mutex> lock(progress_mutex);
    started       = steady_seconds();
    stage_started = started;
    JobStatus queued = JobStatus::Queued;
    status.compare_exchange_strong(queued, JobStatus::Running);
}

bool Job::active() const {
    const JobStatus s = status.load();
    return s == JobStatus::Queued || s == JobStatus::Running;
}

void Job::set_progress(const std::string & stage, int done, int total) {
    std::lock_guard<std::mutex> lock(progress_mutex);
    double now = steady_seconds();
    if (stage != progress_stage) {
        if (!progress_stage.empty()) stage_history.push_back({ progress_stage, progress_done, now - stage_started });
        stage_started = now;
        recent.clear();
        recent.push_back({ now, done });
    }
    progress_stage = stage;
    progress_done  = done;
    progress_total = total;
    recent.push_back({ now, done });
    while (recent.size() > 2 && now - recent[1].first > RATE_WINDOW) recent.pop_front();
}

void Job::set_clip(int clip, int clips) {
    std::lock_guard<std::mutex> lock(progress_mutex);
    progress_clip  = clip;
    progress_clips = clips;
}

void Job::add_chunk(std::string wav, double seconds) {
    std::lock_guard<std::mutex> lock(stream_mutex);
    stream_chunks.push_back(std::move(wav));
    stream_seconds += seconds;
}

void Job::add_clip(std::string body, std::string mime) {
    std::lock_guard<std::mutex> lock(stream_mutex);
    clip_results.push_back(std::move(body));
    clip_mime = std::move(mime);
}

bool Job::clip(size_t index, std::string & out, std::string & mime) {
    std::lock_guard<std::mutex> lock(stream_mutex);
    if (index >= clip_results.size()) return false;
    out  = clip_results[index];
    mime = clip_mime;
    return true;
}

bool Job::chunk(size_t index, std::string & out) {
    std::lock_guard<std::mutex> lock(stream_mutex);
    if (index >= stream_chunks.size()) return false;
    out = stream_chunks[index];
    return true;
}

void Job::set_plan(const std::string & abc) {
    std::lock_guard<std::mutex> lock(progress_mutex);
    plan_abc = abc;
}

void Job::finish(std::string body, std::string mime) {
    result_body = std::move(body);
    result_mime = std::move(mime);
    status.store(JobStatus::Done);
}

void Job::fail(const std::string & message) {
    error = message;
    status.store(cancel.load() ? JobStatus::Cancelled : JobStatus::Failed);
}

std::string Job::status_json(int queue_position) {
    nlohmann::json j;
    const JobStatus st = status.load();
    j["id"]     = id;
    j["kind"]   = kind;
    j["status"] = job_status_name(st);
    if (st == JobStatus::Queued && queue_position > 0) j["position"] = queue_position;
    {
        std::lock_guard<std::mutex> lock(progress_mutex);
        double now     = steady_seconds();
        double elapsed = stage_started > 0 ? now - stage_started : 0.0;
        double rate    = 0.0;
        if (!recent.empty() && progress_done > 0) {
            const double span = now - recent.front().first;
            rate              = span > 0.05 ? std::max(0, progress_done - recent.front().second) / span : 0.0;
        }
        std::string unit = stage_unit(progress_stage);
        nlohmann::json p = { { "stage", progress_stage }, { "done", progress_done }, { "total", progress_total }, { "unit", unit },
                             { "rate", rate }, { "average", rate_of(progress_done, elapsed) }, { "elapsed", elapsed } };
        // plan and score stop at an end token, their total is only a budget so there is no honest eta
        const bool budget = progress_stage == "plan" || progress_stage == "abc";
        if (rate > 0 && progress_total > progress_done && !budget) p["eta"] = (progress_total - progress_done) / rate;
        if (progress_clips > 1) {
            p["clip"]  = progress_clip;
            p["clips"] = progress_clips;
        }
        j["progress"] = p;
        j["elapsed"]  = started > 0 ? now - started : 0.0;
        nlohmann::json stages = nlohmann::json::array();
        for (const StageTime & s : stage_history) {
            stages.push_back({ { "stage", s.stage }, { "done", s.done }, { "unit", stage_unit(s.stage) }, { "seconds", s.seconds }, { "rate", rate_of(s.done, s.seconds) } });
        }
        j["stages"] = stages;
        if (!plan_abc.empty()) j["abc"] = plan_abc;
    }
    {
        std::lock_guard<std::mutex> lock(stream_mutex);
        if (!stream_chunks.empty()) j["stream"] = { { "chunks", stream_chunks.size() }, { "seconds", stream_seconds } };
        if (!clip_results.empty()) j["clips_done"] = clip_results.size();
    }
    if (!error.empty()) j["error"] = error;
    return j.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
}

JobQueue::JobQueue(size_t max_jobs) : max_jobs_(max_jobs), thread_([this] { worker(); }) {}

JobQueue::~JobQueue() {
    stop();
}

void JobQueue::stop() {
    {
        std::lock_guard<std::mutex> lock(work_mutex_);
        if (stop_) return;
        stop_ = true;
    }
    {
        // running songs only notice the flag between windows, without it stop waited out the whole song
        std::lock_guard<std::mutex> lock(jobs_mutex_);
        for (auto & [id, job] : jobs_) job->cancel.store(true);
    }
    work_cv_.notify_all();
    if (thread_.joinable()) thread_.join();
    std::unique_lock<std::mutex> lock(work_mutex_);
    work_cv_.wait(lock, [&] { return running_ == 0; });
}

void JobQueue::set_parallel(int n) {
    {
        std::lock_guard<std::mutex> lock(work_mutex_);
        parallel_ = std::max(1, n);
    }
    work_cv_.notify_all();
}

bool JobQueue::can_start() const {
    if (work_.empty()) return false;
    if (running_ == 0) return true;
    const Item & next = work_.front();
    return !next.group.empty() && next.group == running_group_ && running_ < parallel_;
}

std::shared_ptr<Job> JobQueue::create(const std::string & kind) {
    static std::mt19937_64      rng(std::random_device{}());
    std::lock_guard<std::mutex> lock(jobs_mutex_);
    auto                        job = std::make_shared<Job>();
    char                        buf[17];
    snprintf(buf, sizeof(buf), "%016llx", (unsigned long long) rng());
    job->id      = buf;
    job->kind    = kind;
    job->created = std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
    jobs_[job->id] = job;
    order_.push_back(job->id);
    while (order_.size() > max_jobs_) {
        bool evicted = false;
        for (auto it = order_.begin(); it != order_.end(); ++it) {
            auto found = jobs_.find(*it);
            if (found == jobs_.end() || !found->second->active()) {
                if (found != jobs_.end()) jobs_.erase(found);
                order_.erase(it);
                evicted = true;
                break;
            }
        }
        if (!evicted) break;
    }
    return job;
}

std::shared_ptr<Job> JobQueue::find(const std::string & id) {
    std::lock_guard<std::mutex> lock(jobs_mutex_);
    auto                        it = jobs_.find(id);
    return it == jobs_.end() ? nullptr : it->second;
}

int JobQueue::position(const std::string & id) {
    std::lock_guard<std::mutex> lock(work_mutex_);
    for (size_t i = 0; i < work_.size(); i++) {
        if (work_[i].job->id == id) return (int) i + 1;
    }
    return 0;
}

void JobQueue::push(std::shared_ptr<Job> job, std::function<void(Job &)> fn, const std::string & group) {
    {
        std::lock_guard<std::mutex> lock(work_mutex_);
        work_.push_back({ std::move(job), std::move(fn), group });
    }
    work_cv_.notify_all();
}

size_t JobQueue::pending() {
    std::lock_guard<std::mutex> lock(work_mutex_);
    return work_.size();
}

void JobQueue::worker() {
    for (;;) {
        Item item;
        {
            std::unique_lock<std::mutex> lock(work_mutex_);
            work_cv_.wait(lock, [&] { return stop_ || can_start(); });
            if (stop_) return;
            item = std::move(work_.front());
            work_.pop_front();
            if (item.job->cancel.load()) {
                item.job->fail("cancelled before start");
                continue;
            }
            running_++;
            running_group_ = item.group;
        }
        std::thread([this, item = std::move(item)]() mutable {
            item.job->start();
            item.fn(*item.job);
            {
                std::lock_guard<std::mutex> lock(work_mutex_);
                running_--;
            }
            work_cv_.notify_all();
        }).detach();
    }
}

void LogRing::push(const std::string & line) {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        ring_[seq_ % SIZE] = line;
        seq_++;
    }
    cv_.notify_all();
}

uint64_t LogRing::seq() {
    std::lock_guard<std::mutex> lock(mutex_);
    return seq_;
}

std::string LogRing::line(uint64_t index) {
    std::lock_guard<std::mutex> lock(mutex_);
    return ring_[index % SIZE];
}

bool LogRing::wait(uint64_t cursor, int millis) {
    std::unique_lock<std::mutex> lock(mutex_);
    return cv_.wait_for(lock, std::chrono::milliseconds(millis), [&] { return seq_ > cursor; });
}

}  // namespace flash::server
