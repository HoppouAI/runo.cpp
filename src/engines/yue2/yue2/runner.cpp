#include "yue2/runner.h"

#include "yue2/prompt.h"

#include <algorithm>
#include <chrono>

namespace yue2 {

using json = nlohmann::json;

namespace {

double now_seconds() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

bool render_song(Pipeline & pipeline, const Request & request, const StageOverrides & overrides, const Callbacks & cb, RunOutput & out, std::string * err) {
    double nar_start = now_seconds();
    if (!pipeline.synthesize(request.song, out.plan, out.semantic, overrides, cb, out.latents, err)) {
        return false;
    }
    out.nar_seconds = now_seconds() - nar_start;
    if (request.cut_prompt && !request.prompt_tokens.empty() && request.semantic_tokens.empty()) {
        size_t cut = std::min(out.latents.size(), request.prompt_tokens.size() * (size_t) proto::LATENT_DIM);
        out.latents.erase(out.latents.begin(), out.latents.begin() + (std::ptrdiff_t) cut);
    }
    double vae_start = now_seconds();
    if (!pipeline.decode(out.latents, cb, out.audio, err)) {
        return false;
    }
    out.vae_seconds = now_seconds() - vae_start;
    return true;
}

void encode_song(const Request & request, const Callbacks & cb, RunOutput & out) {
    if (cb.on_progress) {
        cb.on_progress(Stage::Encode, 0, 1);
    }
    out.encoded = encode_audio(out.audio, request.output_format, request.mp3_bitrate, out.mime, out.extension);
}

}  // namespace

json RunOutput::summary() const {
    json j;
    j["request"]        = request_to_json(request);
    j["plan"]           = plan_to_json(plan);
    j["semantic"]       = semantic_to_json(semantic);
    j["latent_frames"]  = latents.size() / (size_t) proto::LATENT_DIM;
    j["audio_seconds"]  = audio.seconds();
    j["sample_rate"]    = audio.sample_rate;
    j["nar_seconds"]    = nar_seconds;
    j["vae_seconds"]    = vae_seconds;
    j["total_seconds"]  = total_seconds;
    j["truncated"]      = json{ { "abc", plan.truncated }, { "semantic", semantic.truncated } };
    j["mime"]           = mime;
    return j;
}

std::vector<uint8_t> encode_audio(const Audio & audio, const std::string & format, int mp3_bitrate, std::string & mime, std::string & extension) {
    if (format == "mp3") {
        mime      = "audio/mpeg";
        extension = "mp3";
        return audio_encode_mp3(audio, mp3_bitrate > 0 ? mp3_bitrate : 192);
    }
    mime      = "audio/wav";
    extension = "wav";
    WavFormat wf = format == "wav24" ? WavFormat::Pcm24 : (format == "wav32" ? WavFormat::Float32 : WavFormat::Pcm16);
    return audio_encode_wav(audio, wf);
}

bool run_request(Pipeline & pipeline, const Request & request, const Callbacks & cb, RunOutput & out, std::string * err) {
    out         = RunOutput{};
    out.request = request;
    double start = now_seconds();
    const SongRequest &  song = request.song;
    const BpeTokenizer & tok  = pipeline.model().tokenizer();
    StageOverrides       overrides = request.overrides();

    if (!request.abc_ids.empty() && song.cot != proto::Cot::Off) {
        if (!abc_ids_are_text(request.abc_ids)) {
            if (err) *err = "abc_ids must stay inside the text vocabulary";
            return false;
        }
        out.plan.abc_ids  = request.abc_ids;
        out.plan.abc      = tok.decode(request.abc_ids);
        out.plan.prefix   = prompt_prefix(song, tok, &out.plan.abc_ids);
        out.plan.external = true;
    } else if (!pipeline.plan(song, overrides, cb, out.plan, err)) {
        return false;
    }
    out.request.abc_ids = out.plan.abc_ids;
    if (!out.plan.abc.empty()) {
        out.request.song.abc     = out.plan.abc;
        out.request.song.has_abc = true;
        if (cb.on_plan) {
            cb.on_plan(out.plan.abc);
        }
    }
    if (request.stage == "plan") {
        out.total_seconds = now_seconds() - start;
        return true;
    }

    const bool streaming = request.stream && request.stage == "audio" && request.src_latents.empty();
    bool       streamed  = false;
    if (!request.semantic_tokens.empty()) {
        out.semantic.codec = request.semantic_tokens;
        for (int32_t c : out.semantic.codec) {
            if (c < 0 || c >= proto::CODEC_SIZE) {
                if (err) *err = "semantic_tokens out of range";
                return false;
            }
        }
    } else if (!request.src_latents.empty()) {
        // the source is the performance, nothing for the token stage to write
    } else if (cb.feed) {
        if (!streaming) {
            if (err) *err = "fed codec tokens only render as a stream";
            return false;
        }
        double t0 = now_seconds();
        if (!pipeline.stream(song, out.plan, overrides, cb, nullptr, 0, out.semantic, out.latents, out.audio, err)) {
            return false;
        }
        out.nar_seconds = now_seconds() - t0;
        streamed        = true;
    } else if (streaming) {
        const int skip = request.cut_prompt ? (int) request.prompt_tokens.size() : 0;
        double    t0   = now_seconds();
        if (!pipeline.stream(song, out.plan, overrides, cb, nullptr, skip, out.semantic, out.latents, out.audio, err)) {
            return false;
        }
        out.nar_seconds = now_seconds() - t0;
        streamed        = true;
    } else if (!pipeline.semantic(song, out.plan, overrides, cb, out.semantic, err)) {
        return false;
    }
    out.request.semantic_tokens = out.semantic.codec;
    if (!request.src_latents.empty() && !out.semantic.codec.empty() && out.semantic.codec.size() * proto::LATENT_DIM != request.src_latents.size()) {
        if (err) *err = "src_latents and semantic_tokens have different lengths";
        return false;
    }
    if (request.stage == "semantic") {
        out.total_seconds = now_seconds() - start;
        return true;
    }

    if (streaming && !streamed) {
        double t0 = now_seconds();
        if (!pipeline.stream(song, out.plan, overrides, cb, &out.semantic.codec, 0, out.semantic, out.latents, out.audio, err)) {
            return false;
        }
        out.nar_seconds = now_seconds() - t0;
        streamed        = true;
    }
    if (!streamed && !render_song(pipeline, request, overrides, cb, out, err)) {
        return false;
    }
    encode_song(request, cb, out);
    out.total_seconds = now_seconds() - start;
    return true;
}

bool run_request_batch(Pipeline & pipeline, const std::vector<Request> & requests, const std::vector<Callbacks> & cbs, std::vector<RunOutput> & outs,
                       std::string * err, const ClipDoneFn & on_done) {
    const size_t n = requests.size();
    outs.assign(n, RunOutput{});
    if (n == 0) {
        return true;
    }
    double               start     = now_seconds();
    const BpeTokenizer & tok       = pipeline.model().tokenizer();
    StageOverrides       overrides = requests[0].overrides();
    const std::string &  stage     = requests[0].stage;

    std::vector<SongRequest> plan_songs;
    std::vector<Callbacks>   plan_cbs;
    std::vector<size_t>      plan_idx;
    for (size_t i = 0; i < n; i++) {
        const Request & request = requests[i];
        RunOutput &     out     = outs[i];
        out.request             = request;
        if (request.src_latents.size() || request.stage != stage) {
            if (err) *err = "batched songs must share the stage and cannot be renderer covers";
            return false;
        }
        if (!request.abc_ids.empty() && request.song.cot != proto::Cot::Off) {
            if (!abc_ids_are_text(request.abc_ids)) {
                if (err) *err = "abc_ids must stay inside the text vocabulary";
                return false;
            }
            out.plan.abc_ids  = request.abc_ids;
            out.plan.abc      = tok.decode(request.abc_ids);
            out.plan.prefix   = prompt_prefix(request.song, tok, &out.plan.abc_ids);
            out.plan.external = true;
            continue;
        }
        plan_songs.push_back(request.song);
        plan_cbs.push_back(cbs[i]);
        plan_idx.push_back(i);
    }
    std::vector<PlanResult> plans;
    if (!pipeline.plan_batch(plan_songs, overrides, plan_cbs, plans, err)) {
        return false;
    }
    for (size_t k = 0; k < plan_idx.size(); k++) {
        outs[plan_idx[k]].plan = std::move(plans[k]);
    }
    for (size_t i = 0; i < n; i++) {
        RunOutput & out     = outs[i];
        out.request.abc_ids = out.plan.abc_ids;
        if (!out.plan.abc.empty()) {
            out.request.song.abc     = out.plan.abc;
            out.request.song.has_abc = true;
            if (cbs[i].on_plan) {
                cbs[i].on_plan(out.plan.abc);
            }
        }
    }
    if (stage == "plan") {
        for (RunOutput & out : outs) out.total_seconds = now_seconds() - start;
        return true;
    }

    std::vector<SongRequest> sem_songs;
    std::vector<PlanResult>  sem_plans;
    std::vector<Callbacks>   sem_cbs;
    std::vector<size_t>      sem_idx;
    for (size_t i = 0; i < n; i++) {
        const Request & request = requests[i];
        if (!request.semantic_tokens.empty()) {
            for (int32_t c : request.semantic_tokens) {
                if (c < 0 || c >= proto::CODEC_SIZE) {
                    if (err) *err = "semantic_tokens out of range";
                    return false;
                }
            }
            outs[i].semantic.codec = request.semantic_tokens;
            continue;
        }
        sem_songs.push_back(outs[i].request.song);
        sem_plans.push_back(outs[i].plan);
        sem_cbs.push_back(cbs[i]);
        sem_idx.push_back(i);
    }
    std::vector<SemanticResult> sems;
    if (!pipeline.semantic_batch(sem_songs, sem_plans, overrides, sem_cbs, sems, err)) {
        return false;
    }
    for (size_t k = 0; k < sem_idx.size(); k++) {
        outs[sem_idx[k]].semantic = std::move(sems[k]);
    }
    for (RunOutput & out : outs) {
        out.request.semantic_tokens = out.semantic.codec;
    }
    if (stage == "semantic") {
        for (RunOutput & out : outs) out.total_seconds = now_seconds() - start;
        return true;
    }

    // the renderer is compute bound so batching it gains nothing, each song renders on its own
    for (size_t i = 0; i < n; i++) {
        if (cbs[i].on_clip) {
            cbs[i].on_clip((int) i, (int) n);
        }
        if (!render_song(pipeline, requests[i], requests[i].overrides(), cbs[i], outs[i], err)) {
            return false;
        }
        encode_song(requests[i], cbs[i], outs[i]);
        outs[i].total_seconds = now_seconds() - start;
        if (on_done) on_done(i, outs[i]);
    }
    return true;
}

}  // namespace yue2
