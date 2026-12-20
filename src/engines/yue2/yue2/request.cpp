#include "yue2/request.h"

#include <cmath>

namespace yue2 {

using json = nlohmann::json;

namespace {

bool read_sampling(const json & j, Sampling & s, std::string * err) {
    if (!j.is_object()) {
        if (err) *err = "sampling must be an object";
        return false;
    }
    s.temperature        = j.value("temperature", s.temperature);
    s.top_p              = j.value("top_p", s.top_p);
    s.top_k              = j.value("top_k", s.top_k);
    s.repetition_penalty = j.value("repetition_penalty", s.repetition_penalty);
    s.penalty_window     = j.value("penalty_window", s.penalty_window);
    s.min_tokens         = j.value("min_tokens", s.min_tokens);
    s.max_tokens         = j.value("max_tokens", s.max_tokens);
    if (s.temperature < 0.0f || s.temperature > 5.0f || s.top_p <= 0.0f || s.top_p > 1.0f || s.top_k < 1) {
        if (err) *err = "invalid sampling temperature/top_p/top_k";
        return false;
    }
    if (s.repetition_penalty <= 0.0f || s.penalty_window < 1 || s.penalty_window > 100) {
        if (err) *err = "invalid repetition penalty or window";
        return false;
    }
    if (s.min_tokens < 0 || s.min_tokens > s.max_tokens || s.max_tokens < 1) {
        if (err) *err = "require 0 <= min_tokens <= max_tokens";
        return false;
    }
    return true;
}

bool read_tokens(const json & j, std::vector<int32_t> & out) {
    out.clear();
    if (j.is_array()) {
        for (const json & v : j) {
            if (!v.is_number_integer()) {
                return false;
            }
            out.push_back(v.get<int32_t>());
        }
        return true;
    }
    if (j.is_string()) {
        std::string text = j.get<std::string>();
        size_t      pos  = 0;
        while (pos < text.size()) {
            size_t end = text.find(',', pos);
            if (end == std::string::npos) end = text.size();
            std::string item = text.substr(pos, end - pos);
            if (!item.empty()) out.push_back(std::stoi(item));
            pos = end + 1;
        }
        return true;
    }
    return j.is_null();
}

}  // namespace

StageOverrides Request::overrides() const {
    StageOverrides o;
    o.abc       = has_abc_sampling ? &abc_sampling : nullptr;
    o.semantic  = has_semantic_sampling ? &semantic_sampling : nullptr;
    o.ode_steps   = ode_steps;
    o.er_sde      = solver == "er_sde";
    o.src_latents = src_latents.empty() ? nullptr : &src_latents;
    o.cover_noise = cover_noise;
    o.text_only   = text_only;
    o.src_style   = src_style;
    o.src_lyrics  = src_lyrics;
    o.edit_to     = edit_to;
    o.stream_chunk   = stream_chunk;
    o.stream_overlap = stream_overlap;
    o.stream_soft    = stream_soft;
    o.stream_lookahead = stream_lookahead;
    o.steer        = steer_tokens.empty() ? nullptr : &steer_tokens;
    o.steer_bonus  = steer;
    o.steer_window = steer_window;
    o.steer_follow  = steer_follow;
    o.steer_teacher = steer_teacher;
    o.steer_topk    = steer_topk;
    o.steer_target  = steer_target;
    o.steer_forward = steer_forward;
    o.steer_run     = steer_run;
    o.steer_gain    = steer_gain;
    o.steer_ema     = steer_ema;
    o.prompt_codec  = prompt_tokens.empty() ? nullptr : &prompt_tokens;
    o.blend         = blend;
    o.blend_abc     = blend_abc;
    o.blend_lyrics  = blend_lyrics;
    o.sliders       = active_sliders;
    const bool ref  = !ref_tokens.empty() && ref_latents.size() == ref_tokens.size() * (size_t) proto::LATENT_DIM;
    o.ref_codec     = ref ? &ref_tokens : nullptr;
    o.ref_latents   = ref ? &ref_latents : nullptr;
    o.ref_every     = ref_every;
    return o;
}

bool request_from_json(const json & j, Request & out, std::string * err) {
    out = Request{};
    if (!j.is_object()) {
        if (err) *err = "request must be a JSON object";
        return false;
    }
    if (j.contains("style")) {
        out.song.style = j["style"].is_string() ? j["style"].get<std::string>() : "";
    } else if (j.contains("tags")) {
        out.song.style = j["tags"].is_string() ? j["tags"].get<std::string>() : "";
    }
    out.song.lyrics = j.value("lyrics", "");
    if (!proto::parse_cot(j.value("cot", "full"), out.song.cot)) {
        if (err) *err = "cot must be off, melody or full";
        return false;
    }
    if (j.contains("seed") && j["seed"].is_number()) {
        double seed = j["seed"].get<double>();
        if (seed < 0) {
            if (err) *err = "seed must be non negative";
            return false;
        }
        out.song.seed = j["seed"].is_number_unsigned() ? j["seed"].get<uint64_t>() : (uint64_t) j["seed"].get<int64_t>();
    }
    if (j.contains("abc") && j["abc"].is_string() && !j["abc"].get<std::string>().empty()) {
        out.song.abc     = j["abc"].get<std::string>();
        out.song.has_abc = true;
        if (out.song.cot == proto::Cot::Off) {
            if (err) *err = "an external abc score needs cot=melody or cot=full";
            return false;
        }
    }
    if (j.contains("abc_prefix") && j["abc_prefix"].is_string() && !out.song.has_abc) {
        out.song.abc_prefix = j["abc_prefix"].get<std::string>();
        if (!out.song.abc_prefix.empty() && out.song.cot == proto::Cot::Off) {
            if (err) *err = "abc_prefix needs cot=melody or cot=full";
            return false;
        }
    }
    if (j.contains("cfg_scale") && j["cfg_scale"].is_number()) {
        out.song.cfg_scale = j["cfg_scale"].get<float>();
        if (!std::isfinite(out.song.cfg_scale) || out.song.cfg_scale < 0.0f || out.song.cfg_scale > 20.0f) {
            if (err) *err = "cfg_scale must be within [0, 20]";
            return false;
        }
    }
    if (j.contains("cfg_lyrics") && j["cfg_lyrics"].is_number()) {
        out.song.cfg_lyrics = j["cfg_lyrics"].get<float>();
        if (!std::isfinite(out.song.cfg_lyrics) || out.song.cfg_lyrics > 20.0f) {
            if (err) *err = "cfg_lyrics must be at most 20";
            return false;
        }
    }
    out.song.id = j.value("id", "song");
    if (out.song.id.empty() || out.song.id.size() > 180 || out.song.id.find_first_of("/\\:*?\"<>|") != std::string::npos) {
        if (err) *err = "id must be a filename safe identifier";
        return false;
    }
    out.abc_sampling      = Sampling::abc_default();
    out.semantic_sampling = Sampling::semantic_default();
    if (j.contains("abc_sampling") && !j["abc_sampling"].is_null()) {
        out.has_abc_sampling = true;
        if (!read_sampling(j["abc_sampling"], out.abc_sampling, err)) return false;
    }
    if (j.contains("semantic_sampling") && !j["semantic_sampling"].is_null()) {
        out.has_semantic_sampling = true;
        if (!read_sampling(j["semantic_sampling"], out.semantic_sampling, err)) return false;
    }
    out.ode_steps     = j.value("ode_steps", 0);
    out.solver        = j.value("solver", "midpoint");
    if (out.solver != "midpoint" && out.solver != "er_sde") {
        if (err) *err = "solver must be midpoint or er_sde";
        return false;
    }
    out.vae           = j.value("vae", "");
    out.output_format = j.value("output_format", "mp3");
    out.mp3_bitrate   = j.value("mp3_bitrate", 192);
    out.stage         = j.value("stage", "audio");
    out.cover_noise   = j.value("cover_noise", 1.0f);
    out.text_only     = j.value("text_only", false);
    out.src_style     = j.value("src_style", "");
    out.src_lyrics    = j.value("src_lyrics", "");
    out.edit_to       = j.value("edit_to", 0.0f);
    out.stream_chunk   = j.value("stream_chunk", 0);
    out.stream_overlap = j.value("stream_overlap", 25);
    out.stream_soft    = j.value("stream_soft", true);
    out.stream_lookahead = j.value("stream_lookahead", 0);
    out.steer         = j.value("steer", 0.0f);
    out.steer_window  = j.value("steer_window", 0);
    out.steer_follow  = j.value("steer_follow", false);
    out.steer_teacher = j.value("steer_teacher", 0.0f);
    out.cut_prompt    = j.value("cut_prompt", true);
    out.stream        = j.value("stream", false);
    if (out.stream && !j.contains("stream_chunk")) out.stream_chunk = 500;
    if (out.stream && !j.contains("stream_overlap")) out.stream_overlap = 100;
    if (out.stream && !j.contains("stream_lookahead")) out.stream_lookahead = 100;
    out.steer_topk    = j.value("steer_topk", 0);
    out.steer_target  = j.value("steer_target", 0.0f);
    out.steer_forward = j.value("steer_forward", false);
    out.steer_run     = j.value("steer_run", 0);
    out.steer_gain    = j.value("steer_gain", 0.5f);
    out.steer_ema     = j.value("steer_ema", 25);
    out.blend         = j.value("blend", 0.0f);
    out.blend_abc     = j.value("blend_abc", "");
    out.blend_lyrics  = j.value("blend_lyrics", "");
    if (j.contains("sliders")) {
        const json & s = j["sliders"];
        if (!s.is_array()) {
            if (err) *err = "sliders must be an array of {name, strength}";
            return false;
        }
        for (const json & e : s) {
            SliderUse use;
            use.name     = e.is_object() ? e.value("name", "") : "";
            use.strength = e.is_object() ? e.value("strength", 1.0f) : 0.0f;
            if (use.name.empty() || !std::isfinite(use.strength) || use.strength < 0.0f || use.strength > 2.0f) {
                if (err) *err = "each slider needs a name and a strength from 0 to 2";
                return false;
            }
            if (use.strength > 0.0f) out.sliders.push_back(use);
        }
        if ((int) out.sliders.size() > MotGraph::max_sliders) {
            if (err) *err = "at most " + std::to_string(MotGraph::max_sliders) + " sliders at once";
            return false;
        }
    }
    if (j.contains("prompt_tokens") && !read_tokens(j["prompt_tokens"], out.prompt_tokens)) {
        if (err) *err = "prompt_tokens must be an integer array";
        return false;
    }
    for (int32_t c : out.prompt_tokens) {
        if (c < 0 || c >= proto::CODEC_SIZE) {
            if (err) *err = "prompt_tokens out of range";
            return false;
        }
    }
    out.ref_every = j.value("ref_every", false);
    if (j.contains("ref_tokens") && !read_tokens(j["ref_tokens"], out.ref_tokens)) {
        if (err) *err = "ref_tokens must be an integer array";
        return false;
    }
    for (int32_t c : out.ref_tokens) {
        if (c < 0 || c >= proto::CODEC_SIZE) {
            if (err) *err = "ref_tokens out of range";
            return false;
        }
    }
    if (j.contains("steer_tokens") && !read_tokens(j["steer_tokens"], out.steer_tokens)) {
        if (err) *err = "steer_tokens must be an integer array";
        return false;
    }
    for (int32_t c : out.steer_tokens) {
        if (c < 0 || c >= proto::CODEC_SIZE) {
            if (err) *err = "steer_tokens out of range";
            return false;
        }
    }
    if (!std::isfinite(out.edit_to) || out.edit_to < 0.0f || out.edit_to >= 1.0f) {
        if (err) *err = "edit_to must be within [0, 1)";
        return false;
    }
    if (out.stream_chunk < 0 || (out.stream_chunk > 0 && (out.stream_overlap < 0 || out.stream_overlap >= out.stream_chunk))) {
        if (err) *err = "stream_chunk must be 0 or positive, with stream_overlap from 0 up to below it";
        return false;
    }
    if (out.stream_lookahead < 0) {
        if (err) *err = "stream_lookahead must be 0 or more";
        return false;
    }
    if (!std::isfinite(out.cover_noise) || out.cover_noise <= 0.0f || out.cover_noise > 1.0f) {
        if (err) *err = "cover_noise must be within (0, 1]";
        return false;
    }
    if (out.output_format != "mp3" && out.output_format != "wav16" && out.output_format != "wav24" && out.output_format != "wav32") {
        if (err) *err = "output_format must be mp3, wav16, wav24 or wav32";
        return false;
    }
    if (out.stage != "plan" && out.stage != "semantic" && out.stage != "audio") {
        if (err) *err = "stage must be plan, semantic or audio";
        return false;
    }
    if (j.contains("abc_ids") && !read_tokens(j["abc_ids"], out.abc_ids)) {
        if (err) *err = "abc_ids must be an integer array";
        return false;
    }
    if (j.contains("semantic_tokens") && !read_tokens(j["semantic_tokens"], out.semantic_tokens)) {
        if (err) *err = "semantic_tokens must be an integer array";
        return false;
    }
    return true;
}

json sampling_to_json(const Sampling & s) {
    return json{ { "temperature", s.temperature },   { "top_p", s.top_p },                   { "top_k", s.top_k },
                 { "repetition_penalty", s.repetition_penalty }, { "penalty_window", s.penalty_window }, { "min_tokens", s.min_tokens },
                 { "max_tokens", s.max_tokens } };
}

json request_to_json(const Request & r) {
    json j;
    j["style"]             = r.song.style;
    j["lyrics"]            = r.song.lyrics;
    j["cot"]               = proto::cot_name(r.song.cot);
    j["seed"]              = r.song.seed;
    j["abc"]               = r.song.has_abc ? r.song.abc : "";
    if (!r.song.abc_prefix.empty()) j["abc_prefix"] = r.song.abc_prefix;
    j["cfg_scale"]        = r.song.cfg_scale >= 0.0f ? json(r.song.cfg_scale) : json(nullptr);
    j["cfg_lyrics"]       = r.song.cfg_lyrics >= 0.0f ? json(r.song.cfg_lyrics) : json(nullptr);
    j["id"]                = r.song.id;
    j["abc_sampling"]      = sampling_to_json(r.abc_sampling);
    j["semantic_sampling"] = sampling_to_json(r.semantic_sampling);
    j["ode_steps"]         = r.ode_steps;
    j["solver"]            = r.solver;
    j["vae"]               = r.vae;
    j["output_format"]     = r.output_format;
    j["mp3_bitrate"]       = r.mp3_bitrate;
    j["stage"]             = r.stage;
    j["abc_ids"]           = r.abc_ids;
    j["semantic_tokens"]   = r.semantic_tokens;
    j["cover_noise"]       = r.cover_noise;
    j["text_only"]         = r.text_only;
    j["src_style"]         = r.src_style;
    j["src_lyrics"]        = r.src_lyrics;
    j["edit_to"]           = r.edit_to;
    j["stream_chunk"]      = r.stream_chunk;
    j["stream_overlap"]    = r.stream_overlap;
    j["stream_soft"]       = r.stream_soft;
    j["stream_lookahead"]  = r.stream_lookahead;
    j["steer"]             = r.steer;
    j["steer_window"]      = r.steer_window;
    j["steer_follow"]      = r.steer_follow;
    j["steer_teacher"]     = r.steer_teacher;
    j["cut_prompt"]        = r.cut_prompt;
    j["stream"]            = r.stream;
    j["steer_topk"]        = r.steer_topk;
    j["steer_target"]      = r.steer_target;
    j["steer_forward"]     = r.steer_forward;
    j["steer_run"]         = r.steer_run;
    j["steer_gain"]        = r.steer_gain;
    j["steer_ema"]         = r.steer_ema;
    json sliders           = json::array();
    for (const SliderUse & s : r.sliders) {
        sliders.push_back({ { "name", s.name }, { "strength", s.strength } });
    }
    j["sliders"] = sliders;
    return j;
}

json request_defaults() {
    Request r;
    r.abc_sampling      = Sampling::abc_default();
    r.semantic_sampling = Sampling::semantic_default();
    return request_to_json(r);
}

json stats_to_json(const GenerateStats & s) {
    return json{ { "prefix_tokens", s.prefix_tokens }, { "output_tokens", s.output_tokens }, { "truncated", s.truncated },
                 { "prefill_seconds", s.prefill_seconds }, { "seconds", s.seconds } };
}

json plan_to_json(const PlanResult & plan) {
    return json{ { "abc", plan.abc }, { "abc_ids", plan.abc_ids }, { "prefix_tokens", plan.prefix.size() }, { "external", plan.external },
                 { "truncated", plan.truncated }, { "timing", stats_to_json(plan.stats) } };
}

json semantic_to_json(const SemanticResult & semantic) {
    return json{ { "tokens", semantic.codec.size() }, { "truncated", semantic.truncated }, { "timing", stats_to_json(semantic.stats) } };
}

}  // namespace yue2
