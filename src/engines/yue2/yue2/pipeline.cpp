#include "yue2/pipeline.h"

#include "common/backend.h"
#include "common/log.h"
#include "yue2/prompt.h"

#include <algorithm>
#include <chrono>

namespace yue2 {

namespace {

double now_seconds() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

}  // namespace

const char * stage_name(Stage stage) {
    switch (stage) {
        case Stage::Plan:       return "plan";
        case Stage::Semantic:   return "semantic";
        case Stage::Synthesize: return "synthesize";
        case Stage::Decode:     return "decode";
        case Stage::Encode:     return "encode";
    }
    return "?";
}

Pipeline::Pipeline(const MotModel & model, OobleckVae * vae, const PipelineOptions & options)
    : model_(model), vae_(vae), opt_(options), engine_(model, options.engine) {}

bool Pipeline::ready(std::string * err) {
    return engine_.ready(err);
}

int Pipeline::context() const {
    int ctx = opt_.context > 0 ? opt_.context : model_.generation_config().context;
    return std::min(ctx, opt_.engine.kv_size);
}

int Pipeline::ode_steps(const StageOverrides & overrides) const {
    if (overrides.ode_steps > 0) {
        return overrides.ode_steps;
    }
    return opt_.ode_steps > 0 ? opt_.ode_steps : model_.generation_config().ode_steps;
}

int Pipeline::vae_core_frames() const {
    if (opt_.vae_core_frames > 0) {
        return opt_.vae_core_frames;
    }
    HelperScope side;
    if (!backend().has_gpu()) {
        return 512;
    }
    size_t free_bytes = 0, total_bytes = 0;
    backend_memory(&free_bytes, &total_bytes);
    return vae_->core_frames_for(free_bytes);
}

void Pipeline::release() {
    engine_.release();
    if (vae_) {
        HelperScope side;
        vae_->release();
    }
}

bool Pipeline::plan(const SongRequest & request, const StageOverrides & overrides, const Callbacks & cb, PlanResult & out, std::string * err) {
    std::vector<PlanResult> results;
    if (!plan_batch({ request }, overrides, { cb }, results, err)) {
        return false;
    }
    out = std::move(results[0]);
    return true;
}

bool Pipeline::plan_batch(const std::vector<SongRequest> & requests, const StageOverrides & overrides, const std::vector<Callbacks> & cbs,
                          std::vector<PlanResult> & out, std::string * err) {
    const BpeTokenizer & tok = model_.tokenizer();
    out.assign(requests.size(), PlanResult{});
    std::vector<GenerateLane>         lanes;
    std::vector<size_t>               which;
    std::vector<std::vector<int32_t>> opening(requests.size());
    for (size_t i = 0; i < requests.size(); i++) {
        const SongRequest & request = requests[i];
        PlanResult &        o       = out[i];
        if (request.cot == proto::Cot::Off) {
            o.prefix = prompt_prefix(request, tok, nullptr);
            continue;
        }
        if (request.has_abc) {
            o.abc      = request.abc;
            o.abc_ids  = tok.encode(request.abc);
            o.prefix   = prompt_prefix(request, tok, &o.abc_ids);
            o.external = true;
            continue;
        }
        GenerateLane lane;
        lane.prefix = prompt_prefix(request, tok, nullptr);
        if (!request.abc_prefix.empty()) {
            opening[i] = tok.encode(request.abc_prefix);
            lane.prefix.insert(lane.prefix.end(), opening[i].begin(), opening[i].end());
        }
        lane.sampler.sampling = overrides.abc ? *overrides.abc : model_.generation_config().abc;
        lane.sampler.phase    = Phase::Abc;
        lane.seed             = request.seed;
        lane.on_token         = cbs[i].on_token;
        lane.sliders          = overrides.sliders;
        lanes.push_back(std::move(lane));
        which.push_back(i);
    }
    if (!engine_.generate_batch(lanes, cbs.empty() ? CancelFn{} : cbs[0].cancelled, err)) {
        return false;
    }
    for (size_t k = 0; k < lanes.size(); k++) {
        PlanResult & o = out[which[k]];
        o.abc_ids      = std::move(opening[which[k]]);
        o.abc_ids.insert(o.abc_ids.end(), lanes[k].tokens.begin(), lanes[k].tokens.end());
        o.abc          = tok.decode(o.abc_ids);
        o.prefix       = prompt_prefix(requests[which[k]], tok, &o.abc_ids);
        o.stats        = lanes[k].stats;
        o.truncated    = o.stats.truncated;
    }
    return true;
}

bool Pipeline::semantic(const SongRequest & request, const PlanResult & plan, const StageOverrides & overrides, const Callbacks & cb,
                        SemanticResult & out, std::string * err) {
    std::vector<SemanticResult> results;
    if (!semantic_batch({ request }, { plan }, overrides, { cb }, results, err)) {
        return false;
    }
    out = std::move(results[0]);
    return true;
}

bool Pipeline::semantic_batch(const std::vector<SongRequest> & requests, const std::vector<PlanResult> & plans, const StageOverrides & overrides,
                              const std::vector<Callbacks> & cbs, std::vector<SemanticResult> & out, std::string * err) {
    out.assign(requests.size(), SemanticResult{});
    SamplerOptions so;
    so.sampling      = overrides.semantic ? *overrides.semantic : model_.generation_config().semantic;
    so.phase         = Phase::Semantic;
    so.steer         = overrides.steer;
    so.steer_bonus   = overrides.steer_bonus;
    so.steer_window  = overrides.steer_window;
    so.steer_follow  = overrides.steer_follow;
    so.steer_teacher = overrides.steer_teacher;
    so.steer_topk    = overrides.steer_topk;
    so.steer_target  = overrides.steer_target;
    so.steer_forward = overrides.steer_forward;
    so.steer_run     = overrides.steer_run;
    so.steer_gain    = overrides.steer_gain;
    so.steer_ema     = overrides.steer_ema;
    if (so.steer && (so.steer_bonus != 0.0f || so.steer_teacher > 0.0f)) {
        LOG_INFO("semantic: leaning toward %zu source tokens, bonus %.2f, window %d%s%s, teacher %.2f, top k %d, target %.2f, run cap %d, gain %.2f over %d", so.steer->size(),
                 so.steer_bonus, so.steer_window, so.steer_follow ? ", following" : "", so.steer_forward ? ", forward only" : "", so.steer_teacher, so.steer_topk,
                 so.steer_target, so.steer_run, so.steer_gain, so.steer_ema);
    }
    if (overrides.prompt_codec) {
        LOG_INFO("semantic: continuing after %zu forced source tokens", overrides.prompt_codec->size());
    }
    const bool blend = overrides.prompt_codec && overrides.blend > 0.0f && overrides.blend < 1.0f;
    if (blend) {
        LOG_INFO("semantic: blending %.2f of the run that heard %zu reference tokens with one that did not, style guidance %.2f", overrides.blend,
                 overrides.prompt_codec->size(), requests.empty() ? 1.0f : requests[0].guidance());
    }
    std::vector<GenerateLane> lanes(requests.size());
    for (size_t i = 0; i < requests.size(); i++) {
        const SongRequest & request = requests[i];
        GenerateLane &      lane    = lanes[i];
        lane.sliders                = overrides.sliders;
        if (blend) {
            SongRequest plain = request;
            plain.abc         = overrides.blend_abc.empty() ? request.abc : overrides.blend_abc;
            plain.has_abc     = !plain.abc.empty();
            if (!overrides.blend_lyrics.empty()) {
                plain.lyrics = overrides.blend_lyrics;
            }
            lane.sampler            = so;
            lane.sampler.legacy_off = request.cot == proto::Cot::Off;
            lane.cfg_scale          = overrides.blend;
            lane.seed               = request.seed;
            lane.on_token           = cbs[i].on_token;
            lane.prefix             = plans[i].prefix;
            for (int32_t c : *overrides.prompt_codec) {
                lane.prefix.push_back(c + proto::CODEC_OFFSET);
            }
            lane.negative = prompt_prefix(plain, model_.tokenizer(), nullptr);
            const float guidance = plain.guidance();
            if (guidance != 1.0f) {
                lane.text_negative = negative_prefix(plain, model_.tokenizer(), plain.has_abc ? model_.tokenizer().encode(plain.abc) : std::vector<int32_t>{});
                lane.text_cfg      = guidance;
            }
            continue;
        }
        const float         guidance = request.guidance();
        lane.sampler                 = so;
        lane.sampler.legacy_off      = request.cot == proto::Cot::Off;
        lane.cfg_scale               = guidance;
        lane.seed                    = request.seed;
        lane.on_token                = cbs[i].on_token;
        lane.prefix                  = plans[i].prefix;
        const float lyrics = request.lyrics_guidance();
        // the continue path keeps one guidance, same as the reference impl
        if (lyrics != guidance && !overrides.prompt_codec) {
            SongRequest bare        = request;
            bare.lyrics.clear();
            lane.negative           = negative_prefix(request, model_.tokenizer(), plans[i].abc_ids);
            lane.text_negative      = prompt_prefix(bare, model_.tokenizer(), &plans[i].abc_ids);
            lane.text_cfg           = lyrics;
            lane.lyric_split        = true;
            if (i == 0) LOG_INFO("semantic: guidance %.2f for the music, %.2f for the lyrics, a third run without the lyrics", guidance, lyrics);
            continue;
        }
        if (guidance != 1.0f) {
            lane.negative = negative_prefix(request, model_.tokenizer(), plans[i].abc_ids);
        }
        if (overrides.prompt_codec) {
            for (int32_t c : *overrides.prompt_codec) {
                lane.prefix.push_back(c + proto::CODEC_OFFSET);
                if (guidance != 1.0f) {
                    lane.negative.push_back(c + proto::CODEC_OFFSET);
                }
            }
        }
    }
    if (!engine_.generate_batch(lanes, cbs.empty() ? CancelFn{} : cbs[0].cancelled, err)) {
        return false;
    }
    for (size_t i = 0; i < requests.size(); i++) {
        SemanticResult & o = out[i];
        o.codec.reserve(lanes[i].tokens.size() + (overrides.prompt_codec ? overrides.prompt_codec->size() : 0));
        if (overrides.prompt_codec) {
            o.codec = *overrides.prompt_codec;
        }
        for (int32_t id : lanes[i].tokens) {
            o.codec.push_back(id - proto::CODEC_OFFSET);
        }
        o.stats     = lanes[i].stats;
        o.truncated = o.stats.truncated;
    }
    return true;
}

bool Pipeline::synthesize(const SongRequest & request, const PlanResult & plan, const SemanticResult & semantic, const StageOverrides & overrides,
                          const Callbacks & cb, std::vector<float> & latents, std::string * err) {
    if (!model_.has_nar()) {
        if (err) *err = "model was loaded without the NAR weights";
        return false;
    }
    NarOptions nar;
    nar.steps     = ode_steps(overrides);
    nar.er_sde    = overrides.er_sde;
    nar.context   = context();
    nar.init      = overrides.src_latents;
    nar.t0        = overrides.cover_noise;
    nar.text_only = overrides.text_only;
    nar.frames    = overrides.src_latents ? (int) (overrides.src_latents->size() / (size_t) model_.hparams().latent_dim) : 0;
    nar.edit_to   = overrides.edit_to;
    nar.chunk     = overrides.stream_chunk;
    nar.overlap   = overrides.stream_overlap;
    nar.soft       = overrides.stream_soft;
    nar.lookahead  = overrides.stream_lookahead;
    std::vector<int32_t> src_prefix;
    if (nar.init && !overrides.src_style.empty()) {
        SongRequest src = request;
        src.style       = overrides.src_style;
        src.lyrics      = overrides.src_lyrics.empty() ? request.lyrics : overrides.src_lyrics;
        src.cot         = proto::Cot::Off;
        src.has_abc     = false;
        src_prefix      = prompt_prefix(src, model_.tokenizer(), nullptr);
        nar.src_prefix  = &src_prefix;
    }
    if (nar.init) {
        LOG_INFO("nar: cover from the source at noise %.2f%s%s", nar.t0, nar.text_only || semantic.codec.empty() ? ", text only" : "",
                 nar.src_prefix ? ", flow edit" : "");
    }
    ProgressFn progress;
    if (cb.on_progress) {
        progress = [&](int done, int total) { cb.on_progress(Stage::Synthesize, done, total); };
    }
    double start = now_seconds();
    if (!nar_synthesize(engine_, plan.prefix, semantic.codec, request.seed, nar, cb.cancelled, progress, latents, err)) {
        return false;
    }
    double seconds = now_seconds() - start;
    LOG_INFO("nar: %zu frames in %.1fs", latents.size() / (size_t) model_.hparams().latent_dim, seconds);
    return true;
}

bool Pipeline::stream(const SongRequest & request, const PlanResult & plan, const StageOverrides & overrides, const Callbacks & cb,
                      const std::vector<int32_t> * given, int skip, SemanticResult & sem, std::vector<float> & latents, Audio & audio, std::string * err) {
    if (!model_.has_nar() || !vae_) {
        if (err) *err = "streaming needs the NAR weights and a vae";
        return false;
    }
    NarOptions nar;
    nar.steps   = ode_steps(overrides);
    nar.er_sde  = overrides.er_sde;
    nar.chunk   = overrides.stream_chunk;
    nar.overlap = overrides.stream_overlap;
    nar.soft      = overrides.stream_soft;
    nar.lookahead = overrides.stream_lookahead;
    nar.cache     = engine_.stream_cache(overrides.stream_slot);
    nar.ref_codec   = overrides.ref_codec;
    nar.ref_latents = overrides.ref_latents;
    nar.ref_every   = overrides.ref_every;
    PieceRenderer      pieces(engine_, plan.prefix, nar, request.seed);
    const VaeHparams & vh    = vae_->hparams();
    const int          halo  = vh.halo_frames;
    const int          dim   = vh.latent_dim;
    int                sent  = skip;
    int                index = 0;
    audio                    = Audio{};
    double start             = now_seconds();
    LOG_INFO("stream: pieces of %d frames, %d held over, %d lookahead, %d %s steps", pieces.piece_frames(), nar.overlap, nar.lookahead, nar.steps,
             nar.er_sde ? "er sde" : "midpoint");

    // decodes settled frames past what went out, keeping a halo of lookahead until the song is over
    auto flush = [&](bool final, std::string * e) -> bool {
        const int settled = pieces.settled();
        const int ready   = final ? settled : settled - halo;
        if (ready <= sent) {
            return true;
        }
        const int          lo = std::max(0, sent - halo);
        std::vector<float> window(pieces.latents().begin() + (size_t) lo * dim, pieces.latents().begin() + (size_t) settled * dim);
        Audio              part;
        HelperScope        side;
        if (!vae_->decode(window, std::min(256, vae_core_frames()), part, cb.cancelled, nullptr, e)) {
            return false;
        }
        const int64_t from = std::min(part.frames(), (int64_t) (sent - lo) * vh.ratio);
        const int64_t to   = std::min(part.frames(), (int64_t) (ready - lo) * vh.ratio);
        Audio         piece;
        piece.sample_rate = part.sample_rate;
        piece.channels    = part.channels;
        piece.samples.assign(part.samples.begin() + from * part.channels, part.samples.begin() + to * part.channels);
        if (audio.channels == 0) {
            audio.sample_rate = piece.sample_rate;
            audio.channels    = piece.channels;
        }
        audio.samples.insert(audio.samples.end(), piece.samples.begin(), piece.samples.end());
        LOG_INFO("stream: piece %d out, %.1fs of audio after %.1fs", index, audio.seconds(), now_seconds() - start);
        if (cb.on_audio) {
            cb.on_audio(piece, index);
        }
        index++;
        sent = ready;
        return true;
    };
    std::vector<int32_t> codec;
    std::string          fail;
    bool                 broken = false;
    auto                 push   = [&](bool final) {
        if (!broken && (!pieces.feed(codec, final, cb.cancelled, &fail) || !flush(final, &fail))) {
            broken = true;
        }
    };
    if (given) {
        sem.codec = *given;
        codec     = *given;
    } else if (cb.feed) {
        // one piece per gpu turn, so streams sharing the engine take turns piece by piece
        // a piece that fails is usually out of memory, so it gives its cache back and tries again once another stream is done
        auto one = [&](bool final) {
            bool fed = false;
            while (!broken) {
                bool done = false;
                auto work = [&] {
                    if (!fed) fed = pieces.feed(codec, final, cb.cancelled, &fail, 1);
                    done = fed && flush(final && pieces.next() >= (int) codec.size(), &fail);
                    if (!done) pieces.forget();
                };
                if (overrides.stream_turn) overrides.stream_turn(work);
                else work();
                if (done) return;
                broken = !overrides.stream_yield || (cb.cancelled && cb.cancelled()) || !overrides.stream_yield(cb.cancelled);
            }
        };
        struct Leave {
            PieceRenderer & pieces;
            ~Leave() { pieces.forget(); }
        } leave{ pieces };
        for (bool going = true; going && !broken;) {
            std::vector<int32_t> more;
            going = cb.feed(more);
            for (int32_t c : more) {
                if (c < 0 || c >= proto::CODEC_SIZE) {
                    if (err) *err = "fed codec token out of range";
                    return false;
                }
                codec.push_back(c);
            }
            while (!broken && (int) codec.size() >= pieces.needed()) {
                one(false);
            }
        }
        if (cb.cancelled && cb.cancelled()) {
            if (err) *err = "cancelled";
            return false;
        }
        while (!broken && pieces.next() < (int) codec.size()) {
            one(true);
        }
        sem.codec = codec;
    } else {
        if (overrides.prompt_codec) {
            codec = *overrides.prompt_codec;
        }
        Callbacks inner = cb;
        inner.cancelled = [&]() { return broken || (cb.cancelled && cb.cancelled()); };
        inner.on_token  = [&](Phase phase, int32_t token, int step, int budget) {
            if (cb.on_token) {
                cb.on_token(phase, token, step, budget);
            }
            const int32_t code = token - proto::CODEC_OFFSET;
            if (phase != Phase::Semantic || code < 0 || code >= proto::CODEC_SIZE) {
                return;
            }
            codec.push_back(code);
            if ((int) codec.size() >= pieces.needed()) {
                push(false);
            }
        };
        if (!semantic(request, plan, overrides, inner, sem, err)) {
            if (broken && err) *err = fail;
            return false;
        }
        codec = sem.codec;
    }
    if (cb.on_progress) {
        cb.on_progress(Stage::Synthesize, 0, 1);
    }
    if (!cb.feed) push(true);
    if (broken) {
        if (err) *err = fail;
        return false;
    }
    latents = pieces.latents();
    latents.erase(latents.begin(), latents.begin() + (std::ptrdiff_t) std::min(latents.size(), (size_t) skip * dim));
    // a shared engine only got this stream's cache back, the service frees the rest when the last stream ends
    if (!overrides.stream_turn) {
        engine_.release();
        HelperScope side;
        vae_->release();
    }
    LOG_INFO("stream: %d pieces, %.1fs of audio in %.1fs", index, audio.seconds(), now_seconds() - start);
    return true;
}

bool Pipeline::decode(const std::vector<float> & latents, const Callbacks & cb, Audio & out, std::string * err) {
    if (!vae_) {
        if (err) *err = "no vae loaded";
        return false;
    }
    engine_.release();  // the AR/NAR scratch is dead weight now, give the VRAM to the decode tiles
    std::function<void(int, int)> progress;
    if (cb.on_progress) {
        progress = [&](int done, int total) { cb.on_progress(Stage::Decode, done, total); };
    }
    int         core = vae_core_frames();
    HelperScope side;
    size_t      free_bytes = 0, total_bytes = 0;
    backend_memory(&free_bytes, &total_bytes);
    LOG_INFO("vae decode: %zu frames in tiles of %d (%.1f GiB free)", latents.size() / (size_t) vae_->hparams().latent_dim, core, free_bytes / 1073741824.0);
    bool ok = vae_->decode(latents, core, out, cb.cancelled, progress, err);
    vae_->release();
    return ok;
}

bool Pipeline::generate(const SongRequest & request, const StageOverrides & overrides, const Callbacks & cb, SongResult & out, std::string * err) {
    out          = SongResult{};
    double start = now_seconds();
    if (!plan(request, overrides, cb, out.plan, err)) {
        return false;
    }
    if (!semantic(request, out.plan, overrides, cb, out.semantic, err)) {
        return false;
    }
    double nar_start = now_seconds();
    if (!synthesize(request, out.plan, out.semantic, overrides, cb, out.latents, err)) {
        return false;
    }
    out.nar_seconds  = now_seconds() - nar_start;
    double vae_start = now_seconds();
    if (!decode(out.latents, cb, out.audio, err)) {
        return false;
    }
    out.vae_seconds   = now_seconds() - vae_start;
    out.total_seconds = now_seconds() - start;
    LOG_INFO("song: %.1fs of audio in %.1fs (abc %.1fs, semantic %.1fs, nar %.1fs, vae %.1fs)", out.audio.seconds(), out.total_seconds,
             out.plan.stats.seconds, out.semantic.stats.seconds, out.nar_seconds, out.vae_seconds);
    return true;
}

}  // namespace yue2
