#include "server/handlers.h"

#include "common/audio.h"
#include "common/log.h"
#include "service/results.h"

#include <cstdlib>
#include <fstream>
#include <sstream>

using json = nlohmann::json;

namespace yue2::server {

namespace {

const char * BOUNDARY = "yue2-boundary";

void json_error(httplib::Response & res, int status, const std::string & msg) {
    res.status = status;
    res.set_content(json({ { "error", msg } }).dump(), "application/json");
}

void job_created(httplib::Response & res, const Job & job) {
    res.set_content(json({ { "id", job.id } }).dump(), "application/json");
}

std::string part(const std::string & name, const std::string & mime, const std::string & body) {
    std::string s = "--";
    s += BOUNDARY;
    s += "\r\nContent-Type: " + mime + "\r\nContent-Disposition: form-data; name=\"" + name + "\"\r\n\r\n";
    s += body;
    s += "\r\n";
    return s;
}

std::string multipart_close() {
    return std::string("--") + BOUNDARY + "--\r\n";
}

std::string multipart_mime() {
    return std::string("multipart/mixed; boundary=") + BOUNDARY;
}

// pulls the json body out of a plain or multipart request, "request" part or field
bool request_json(const httplib::Request & req, json & out, std::string * err) {
    std::string body;
    if (req.is_multipart_form_data()) {
        if (req.form.has_file("request")) body = req.form.get_file("request").content;
        else if (req.form.has_field("request")) body = req.form.get_field("request");
        else body = "{}";
    } else {
        body = req.body.empty() ? "{}" : req.body;
    }
    out = json::parse(body, nullptr, false);
    if (out.is_discarded() || !out.is_object()) {
        *err = "request must be a json object";
        return false;
    }
    return true;
}

Callbacks job_callbacks(Job & job) {
    Callbacks cb;
    cb.on_token    = [&job](Phase phase, int32_t, int step, int budget) { job.set_progress(phase == Phase::Abc ? "abc" : "semantic", step, budget); };
    cb.on_progress = [&job](Stage stage, int done, int total) { job.set_progress(stage_name(stage), done, total); };
    cb.cancelled   = [&job]() { return job.cancel.load(); };
    cb.on_plan     = [&job](const std::string & abc) { job.set_plan(abc); };
    cb.on_audio    = [&job](const Audio & audio, int) {
        std::vector<uint8_t> wav = audio_encode_wav(audio, WavFormat::Pcm16);
        job.add_chunk(std::string(wav.begin(), wav.end()), audio.seconds());
    };
    return cb;
}

void run_generate(ServerState & st, Job & job, Request request, std::string model, bool multipart) {
    std::lock_guard<std::shared_mutex> lock(st.service.work_mutex());
    RunOutput                   out;
    std::string                 err;
    job.set_progress("load", 0, 0);
    if (!st.service.generate(request, model, job_callbacks(job), out, &err)) {
        job.fail(err);
        return;
    }
    json summary       = out.summary();
    summary["request"] = request_to_json(out.request);
    if (!multipart) {
        job.finish(summary.dump(), "application/json");
        return;
    }
    std::string body;
    if (!out.encoded.empty()) body += part("audio", out.mime, std::string(out.encoded.begin(), out.encoded.end()));
    if (!out.latents.empty()) body += part("latent", "application/octet-stream", std::string((const char *) out.latents.data(), out.latents.size() * sizeof(float)));
    body += part("result", "application/json", summary.dump());
    body += multipart_close();
    job.finish(body, multipart_mime());
}

void run_generate_batch(ServerState & st, Job & job, std::vector<Request> requests, std::string model, bool multipart) {
    std::lock_guard<std::shared_mutex> lock(st.service.work_mutex());
    std::vector<RunOutput>      outs;
    std::string                 err;
    job.set_progress("load", 0, 0);
    // only the first clip reports tokens, the lanes move together so one counter is enough
    std::vector<Callbacks> cbs(requests.size());
    for (size_t i = 0; i < cbs.size(); i++) {
        Callbacks full = job_callbacks(job);
        cbs[i].cancelled   = full.cancelled;
        cbs[i].on_progress = full.on_progress;
        cbs[i].on_clip     = [&job](int clip, int clips) { job.set_clip(clip, clips); };
        if (i == 0) {
            cbs[i].on_token = full.on_token;
            cbs[i].on_plan  = full.on_plan;
        }
    }
    auto clip_parts = [](const RunOutput & out, const std::string & suffix) {
        json summary       = out.summary();
        summary["request"] = request_to_json(out.request);
        std::string body;
        if (!out.encoded.empty()) body += part("audio" + suffix, out.mime, std::string(out.encoded.begin(), out.encoded.end()));
        if (!out.latents.empty()) body += part("latent" + suffix, "application/octet-stream", std::string((const char *) out.latents.data(), out.latents.size() * sizeof(float)));
        body += part("result" + suffix, "application/json", summary.dump());
        return body;
    };
    ClipDoneFn on_done;
    if (multipart) on_done = [&job, &clip_parts](size_t, const RunOutput & out) { job.add_clip(clip_parts(out, "") + multipart_close(), multipart_mime()); };
    if (!st.service.generate_batch(requests, model, cbs, outs, &err, on_done)) {
        job.fail(err);
        return;
    }
    if (!multipart) {
        json results = json::array();
        for (const RunOutput & out : outs) {
            json summary       = out.summary();
            summary["request"] = request_to_json(out.request);
            results.push_back(summary);
        }
        job.finish(json({ { "results", results } }).dump(), "application/json");
        return;
    }
    std::string body;
    for (size_t i = 0; i < outs.size(); i++) body += clip_parts(outs[i], "_" + std::to_string(i));
    body += multipart_close();
    job.finish(body, multipart_mime());
}

void handle_generate(ServerState & st, const httplib::Request & req, httplib::Response & res, const char * kind) {
    if (!st.service.find("lm", "")) return json_error(res, 501, "no YuE2 model registered");
    json        j;
    std::string err;
    if (!request_json(req, j, &err)) return json_error(res, 400, err);
    bool synth = std::string(kind) == "synth";
    if (!j.contains("stage")) j["stage"] = synth ? "audio" : "semantic";
    if (!synth && j["stage"] == "audio") return json_error(res, 400, "/lm only runs the plan and semantic stages, use /synth for audio");
    Request request;
    if (!request_from_json(j, request, &err)) return json_error(res, 400, err);
    if (req.is_multipart_form_data() && req.form.has_file("src_latents")) {
        const std::string & content = req.form.get_file("src_latents").content;
        if (content.empty() || content.size() % (proto::LATENT_DIM * sizeof(float))) return json_error(res, 400, "src_latents must be raw f32 [frames * 64]");
        request.src_latents.assign((const float *) content.data(), (const float *) content.data() + content.size() / sizeof(float));
    }
    if (req.is_multipart_form_data() && req.form.has_file("ref_latents")) {
        const std::string & content = req.form.get_file("ref_latents").content;
        if (content.size() != request.ref_tokens.size() * proto::LATENT_DIM * sizeof(float)) return json_error(res, 400, "ref_latents must be raw f32 [ref_tokens * 64]");
        request.ref_latents.assign((const float *) content.data(), (const float *) content.data() + content.size() / sizeof(float));
    }
    if (request.song.style.empty() || request.song.lyrics.empty()) return json_error(res, 400, "style and lyrics are required");
    std::string model = j.value("model", "");
    if (!model.empty() && !st.service.find("lm", model)) return json_error(res, 400, "unknown model '" + model + "'");
    if (request.stage == "audio" && !st.service.find("vae", "")) return json_error(res, 501, "no VAE registered, cannot produce audio");
    if (!request.vae.empty() && !st.service.find("vae", request.vae)) return json_error(res, 400, "unknown VAE '" + request.vae + "'");
    if (j.contains("seeds")) {
        if (!j["seeds"].is_array() || j["seeds"].empty() || j["seeds"].size() > (size_t) MAX_LANES) {
            return json_error(res, 400, "seeds must be an array of 1 to " + std::to_string(MAX_LANES) + " seeds");
        }
        if (!request.src_latents.empty()) return json_error(res, 400, "a renderer cover cannot be batched");
        std::vector<Request> requests;
        for (const json & s : j["seeds"]) {
            if (!s.is_number_integer()) return json_error(res, 400, "seeds must be integers");
            Request r   = request;
            r.song.seed = s.get<uint64_t>();
            r.stream    = false;
            requests.push_back(std::move(r));
        }
        auto job = st.jobs.create(kind);
        LOG_INFO("job %s created (%s, stage %s, %zu songs batched)", job->id.c_str(), kind, request.stage.c_str(), requests.size());
        st.jobs.push(job, [&st, requests, model, synth](Job & jb) { run_generate_batch(st, jb, requests, model, synth); });
        return job_created(res, *job);
    }
    auto job = st.jobs.create(kind);
    LOG_INFO("job %s created (%s, stage %s)", job->id.c_str(), kind, request.stage.c_str());
    st.jobs.push(job, [&st, request, model, synth](Job & jb) { run_generate(st, jb, request, model, synth); });
    job_created(res, *job);
}

void handle_transcribe(ServerState & st, const httplib::Request & req, httplib::Response & res) {
    if (!st.service.find("transcriber", "")) return json_error(res, 501, "no SheetSage2 model registered");
    if (!req.is_multipart_form_data() || !req.form.has_file("audio")) return json_error(res, 400, "multipart/form-data with an 'audio' part is required");
    json        j;
    std::string err;
    if (!request_json(req, j, &err)) return json_error(res, 400, err);
    TranscribeRequest tr;
    if (!tr.parse(j, &err)) return json_error(res, 400, err);
    Audio audio;
    if (!audio_read_memory((const uint8_t *) req.form.get_file("audio").content.data(), req.form.get_file("audio").content.size(), audio, &err)) {
        return json_error(res, 400, "cannot decode audio: " + err);
    }
    auto job = st.jobs.create("transcribe");
    LOG_INFO("job %s created (transcribe, %.1f s)", job->id.c_str(), audio.seconds());
    st.jobs.push(job, [&st, audio, tr](Job & jb) {
        std::lock_guard<std::shared_mutex> lock(st.service.work_mutex());
        sheetsage::Transcription    result;
        std::string                 e;
        auto progress = [&jb](const sheetsage::Progress & p) { jb.set_progress(p.stage, p.tokens ? p.tokens : p.window, p.windows); };
        if (!st.service.transcribe(audio, tr.options, progress, [&jb]() { return jb.cancel.load(); }, result, &e)) return jb.fail(e);
        sheetsage::ExportResult exported = sheetsage::export_transcription(result, st.service.transcriber_vocab(), tr.options.melody_only, tr.options.grid);
        st.service.drop_helpers();
        jb.finish(transcription_json(result, exported).dump(), "application/json");
    });
    job_created(res, *job);
}

void handle_tokenize(ServerState & st, const httplib::Request & req, httplib::Response & res) {
    if (!st.service.find("tokenizer", "")) return json_error(res, 501, "no audio tokenizer model registered");
    if (!req.is_multipart_form_data() || !req.form.has_file("audio")) return json_error(res, 400, "multipart/form-data with an 'audio' part is required");
    Audio       audio;
    std::string err;
    const std::string & content = req.form.get_file("audio").content;
    if (!audio_read_memory((const uint8_t *) content.data(), content.size(), audio, &err)) return json_error(res, 400, "cannot decode audio: " + err);
    const std::string model = req.form.has_field("model") ? req.form.get_field("model") : "";
    if (!model.empty() && !st.service.find("tokenizer", model)) return json_error(res, 400, "unknown audio tokenizer '" + model + "'");
    auto job = st.jobs.create("tokenize");
    LOG_INFO("job %s created (tokenize, %.1f s)", job->id.c_str(), audio.seconds());
    st.jobs.push(job, [&st, audio, model](Job & jb) {
        std::lock_guard<std::shared_mutex> lock(st.service.work_mutex());
        std::vector<int32_t>        codes;
        int                         frame_hz = 0;
        std::string                 e;
        auto progress = [&jb](int done, int total) { jb.set_progress("tokenize", done, total); };
        if (!st.service.tokenize(audio, model, progress, [&jb]() { return jb.cancel.load(); }, codes, &frame_hz, &e)) return jb.fail(e);
        json out = { { "codes", codes },          { "frame_hz", frame_hz }, { "frames", codes.size() },
                     { "seconds", audio.seconds() }, { "model", st.service.tokenizer_name() } };
        st.service.drop_helpers();
        jb.finish(out.dump(), "application/json");
    });
    job_created(res, *job);
}

void handle_vae(ServerState & st, const httplib::Request & req, httplib::Response & res) {
    if (!st.service.find("vae", "")) return json_error(res, 501, "no VAE registered");
    if (!req.is_multipart_form_data()) return json_error(res, 400, "multipart/form-data is required");
    bool has_audio = req.form.has_file("audio"), has_latents = req.form.has_file("src_latents");
    if (has_audio == has_latents) return json_error(res, 400, "provide exactly one of 'audio' (encode) or 'src_latents' (decode)");
    json        j;
    std::string err;
    if (!request_json(req, j, &err)) return json_error(res, 400, err);
    if (has_audio) {
        Audio audio;
        const std::string & content = req.form.get_file("audio").content;
        if (!audio_read_memory((const uint8_t *) content.data(), content.size(), audio, &err)) return json_error(res, 400, "cannot decode audio: " + err);
        auto job = st.jobs.create("vae_encode");
        LOG_INFO("job %s created (vae encode, %.1f s)", job->id.c_str(), audio.seconds());
        st.jobs.push(job, [&st, audio](Job & jb) {
            std::lock_guard<std::shared_mutex> lock(st.service.work_mutex());
            std::vector<float>          latents;
            std::string                 e;
            jb.set_progress("vae_encode", 0, 1);
            if (!st.service.vae_encode(audio, latents, &e)) return jb.fail(e);
            jb.finish(std::string((const char *) latents.data(), latents.size() * sizeof(float)), "application/octet-stream");
        });
        return job_created(res, *job);
    }
    const std::string & content = req.form.get_file("src_latents").content;
    if (content.empty() || content.size() % 256) return json_error(res, 400, "src_latents must be raw f32 [frames * 64]");
    std::vector<float> latents((const float *) content.data(), (const float *) content.data() + content.size() / sizeof(float));
    std::string        format  = j.value("output_format", "mp3");
    int                bitrate = j.value("mp3_bitrate", 192);
    auto               job     = st.jobs.create("vae_decode");
    LOG_INFO("job %s created (vae decode, %zu frames)", job->id.c_str(), latents.size() / 64);
    st.jobs.push(job, [&st, latents, format, bitrate](Job & jb) {
        std::lock_guard<std::shared_mutex> lock(st.service.work_mutex());
        Audio                       audio;
        std::string                 e;
        auto progress = [&jb](int done, int total) { jb.set_progress("decode", done, total); };
        if (!st.service.vae_decode(latents, [&jb]() { return jb.cancel.load(); }, progress, audio, &e)) return jb.fail(e);
        std::string          mime, ext;
        std::vector<uint8_t> encoded = encode_audio(audio, format, bitrate, mime, ext);
        if (encoded.empty()) return jb.fail("unknown output_format");
        jb.finish(std::string(encoded.begin(), encoded.end()), mime);
    });
    job_created(res, *job);
}

void handle_job_get(ServerState & st, const httplib::Request & req, httplib::Response & res) {
    if (!req.has_param("id")) return json_error(res, 400, "missing id");
    auto job = st.jobs.find(req.get_param_value("id"));
    if (!job) return json_error(res, 404, "job not found");
    if (req.has_param("chunk")) {
        std::string body;
        long        index = std::strtol(req.get_param_value("chunk").c_str(), nullptr, 10);
        if (index < 0 || !job->chunk((size_t) index, body)) return json_error(res, 404, "chunk not ready");
        res.set_content(body, "audio/wav");
        return;
    }
    if (req.has_param("clip")) {
        std::string body, mime;
        long        index = std::strtol(req.get_param_value("clip").c_str(), nullptr, 10);
        if (index < 0 || !job->clip((size_t) index, body, mime)) return json_error(res, 404, "clip not ready");
        res.set_content(body, mime);
        return;
    }
    if (req.get_param_value("result") == "1") {
        if (job->status.load() != JobStatus::Done) return json_error(res, 404, "result not ready");
        res.set_content(job->result_body, job->result_mime);
        return;
    }
    res.set_content(job->status_json(), "application/json");
}

void handle_job_post(ServerState & st, const httplib::Request & req, httplib::Response & res) {
    if (!req.has_param("id")) return json_error(res, 400, "missing id");
    auto job = st.jobs.find(req.get_param_value("id"));
    if (!job) return json_error(res, 404, "job not found");
    if (req.get_param_value("cancel") != "1") return json_error(res, 400, "unknown action");
    if (job->status.load() == JobStatus::Running) {
        job->cancel.store(true);
        LOG_INFO("job %s cancel requested", job->id.c_str());
    }
    res.set_content(job->status_json(), "application/json");
}

void handle_logs(ServerState & st, const httplib::Request &, httplib::Response & res) {
    res.set_header("Cache-Control", "no-cache");
    res.set_header("X-Accel-Buffering", "no");
    LogRing & ring = st.logs;
    res.set_chunked_content_provider("text/event-stream", [&ring, cursor = uint64_t(0), init = false](size_t, httplib::DataSink & sink) mutable {
        if (!init) {
            uint64_t seq = ring.seq();
            cursor       = seq > LogRing::SIZE ? seq - LogRing::SIZE : 0;
            init         = true;
        }
        ring.wait(cursor, 2000);
        uint64_t seq = ring.seq();
        std::string chunk;
        while (cursor < seq) chunk += "data: " + ring.line(cursor++) + "\n\n";
        if (chunk.empty()) chunk = ": keepalive\n\n";
        return sink.write(chunk.data(), chunk.size());
    });
}

}  // namespace

void register_routes(runo::Routes & svr, ServerState & st) {
    svr.Post("/lm", [&st](const httplib::Request & req, httplib::Response & res) { handle_generate(st, req, res, "lm"); });
    svr.Post("/synth", [&st](const httplib::Request & req, httplib::Response & res) { handle_generate(st, req, res, "synth"); });
    svr.Post("/transcribe", [&st](const httplib::Request & req, httplib::Response & res) { handle_transcribe(st, req, res); });
    svr.Post("/tokenize", [&st](const httplib::Request & req, httplib::Response & res) { handle_tokenize(st, req, res); });
    svr.Post("/vae", [&st](const httplib::Request & req, httplib::Response & res) { handle_vae(st, req, res); });
    svr.Get("/job", [&st](const httplib::Request & req, httplib::Response & res) { handle_job_get(st, req, res); });
    svr.Post("/job", [&st](const httplib::Request & req, httplib::Response & res) { handle_job_post(st, req, res); });
    svr.Get("/health", [](const httplib::Request &, httplib::Response & res) { res.set_content("{\"status\":\"ok\"}", "application/json"); });
    svr.Get("/props", [&st](const httplib::Request &, httplib::Response & res) {
        json props         = st.service.props();
        props["version"]   = st.version;
        props["pending"]   = st.jobs.pending();
        props["webui"]     = !st.webui_gz.empty() || !st.webui_file.empty();
        props["max_batch"] = MAX_LANES;
        props["endpoints"] = { "/lm", "/synth", "/transcribe", "/tokenize", "/vae", "/job", "/health", "/props", "/logs" };
        res.set_content(props.dump(2), "application/json");
    });
    svr.Get("/logs", [&st](const httplib::Request & req, httplib::Response & res) { handle_logs(st, req, res); });
    svr.Get("/", [&st](const httplib::Request & req, httplib::Response & res) {
        if (!st.webui_file.empty()) {
            std::ifstream f(st.webui_file, std::ios::binary);
            std::stringstream ss;
            ss << f.rdbuf();
            res.set_content(ss.str(), "text/html; charset=utf-8");
        } else if (st.webui_gz.empty()) {
            res.set_content("yue2.cpp server is running, start with --webui for the browser ui\n", "text/plain");
        } else if (req.get_header_value("Accept-Encoding").find("gzip") == std::string::npos) {
            res.set_content("this browser does not accept gzip", "text/plain");
        } else {
            res.set_header("Content-Encoding", "gzip");
            res.set_content(st.webui_gz, "text/html; charset=utf-8");
        }
    });
}

}  // namespace yue2::server
