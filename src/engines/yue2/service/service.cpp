#include "service/service.h"

#include "common/backend.h"
#include "common/gguf_file.h"
#include "common/log.h"
#include "../../../server/memory.h"

#include <algorithm>
#include <filesystem>

namespace yue2 {

namespace fs = std::filesystem;

namespace {

std::string kind_for_arch(const std::string & arch) {
    if (arch == "yue2") return "lm";
    if (arch == "yue2_vae") return "vae";
    if (arch == "sheetsage2") return "transcriber";
    if (arch == "mert2") return "tokenizer";
    if (arch == "yue2slider") return "slider";
    return "";
}

// llama.cpp file type ids, shared with the converters and yue2-quantize
std::string quant_name(int64_t file_type) {
    switch (file_type) {
        case 0:  return "f32";
        case 1:  return "f16";
        case 7:  return "q8_0";
        case 14: return "q4_k_s";
        case 15: return "q4_k_m";
        case 16: return "q5_k_s";
        case 17: return "q5_k_m";
        case 18: return "q6_k";
        case 32: return "bf16";
        default: return "type_" + std::to_string(file_type);
    }
}

}  // namespace

bool Service::init(const ServiceOptions & options, std::string * err) {
    opt_ = options;
    BackendOptions be;
    be.device    = opt_.device;
    be.n_threads = opt_.n_threads;
    if (!backend_init(be, err)) return false;
    if (!backend_init_helper(opt_.helper_device, err)) return false;
    for (const std::string & dir : opt_.model_dirs) {
        if (!scan_dir(dir, err)) return false;
    }
    for (const std::string & path : opt_.model_paths) {
        if (!add_model(path, err)) return false;
    }
    return true;
}

bool Service::add_model(const std::string & path, std::string * err) {
    GgufFile file;
    if (!file.open(path, err)) return false;
    ModelInfo info;
    info.path = path;
    info.name = fs::path(path).stem().string();
    info.arch = file.arch();
    info.kind = kind_for_arch(info.arch);
    if (info.kind.empty()) {
        if (err) *err = path + ": unknown architecture '" + info.arch + "'";
        return false;
    }
    info.quant = quant_name(file.get_int("general.file_type", 1));
    if (info.kind == "slider") {
        info.label = file.get_string("yue2slider.label", info.name);
        info.quant = file.get_string("yue2slider.kind", "lora");
    }
    if (info.kind == "lm") {
        int64_t layers = file.get_int("yue2.block_count", 28), heads = file.get_int("yue2.attention.head_count_kv", 8), dim = file.get_int("yue2.attention.key_length", 128);
        info.kv_slot_bytes = (size_t) (layers * 2 * heads * dim * 2);
    }
    std::error_code ec;
    info.bytes = (size_t) fs::file_size(path, ec);
    for (const ModelInfo & m : models_) {
        if (m.path == path) return true;
    }
    // the refined transcriber goes ahead of plain sheetsage2, so it is the one picked when no name is given
    auto first = std::find_if(models_.begin(), models_.end(), [](const ModelInfo & m) { return m.kind == "transcriber"; });
    if (info.kind == "transcriber" && file.has("sheetsage2.refined")) {
        models_.insert(first, info);
    } else {
        models_.push_back(info);
    }
    LOG_INFO("model: %s (%s, %s, %.1f GiB)", info.name.c_str(), info.kind.c_str(), info.quant.c_str(), info.bytes / 1073741824.0);
    return true;
}

bool Service::scan_dir(const std::string & dir, std::string * err) {
    std::error_code ec;
    std::vector<std::string> paths;
    for (const auto & entry : fs::directory_iterator(dir, ec)) {
        if (entry.is_regular_file() && entry.path().extension() == ".gguf") paths.push_back(entry.path().string());
    }
    if (ec) {
        if (err) *err = "cannot read " + dir;
        return false;
    }
    std::sort(paths.begin(), paths.end());
    for (const std::string & p : paths) {
        std::string e;
        if (!add_model(p, &e)) LOG_WARN("skipping %s: %s", p.c_str(), e.c_str());
    }
    return true;
}

const ModelInfo * Service::find(const std::string & kind, const std::string & name) const {
    for (const ModelInfo & m : models_) {
        if (m.kind == kind && (name.empty() || m.name == name)) return &m;
    }
    return nullptr;
}

void Service::preload(const std::string & lm_name) {
    std::string err;
    if (find("lm", lm_name) && !ensure_lm(lm_name, &err)) LOG_WARN("%s", err.c_str());
    if (find("vae", "") && !ensure_vae(true, "", &err)) LOG_WARN("%s", err.c_str());
    if (find("transcriber", "") && !ensure_transcriber("", &err)) LOG_WARN("%s", err.c_str());
}

void Service::unload_all() {
    pipeline_.reset();
    lm_.reset();
    lm_name_.clear();
    vae_.reset();
    vae_name_.clear();
    transcriber_.reset();
    sheetsage_.reset();
    tokenizer_.reset();
    tokenizer_name_.clear();
    sliders_.clear();
}

void Service::drop_helpers() {
    if (opt_.keep_loaded || (!tokenizer_ && !transcriber_)) return;
    LOG_INFO("helper job done, unloading%s%s", tokenizer_ ? " the audio tokenizer" : "", transcriber_ ? (tokenizer_ ? " and sheetsage2" : " sheetsage2") : "");
    tokenizer_.reset();
    tokenizer_name_.clear();
    transcriber_.reset();
    sheetsage_.reset();
}

void Service::release_scratch() {
    if (pipeline_) pipeline_->release();
    HelperScope side;
    if (transcriber_) transcriber_->release();
    if (tokenizer_) tokenizer_->release();
    if (vae_) vae_->release();
}

void Service::rebuild_pipeline() {
    PipelineOptions po;
    po.engine.kv_size  = opt_.kv_size;
    po.engine.ubatch   = opt_.ubatch;
    po.engine.kv_type  = opt_.kv_q8 ? GGML_TYPE_Q8_0 : GGML_TYPE_F16;
    po.vae_core_frames = opt_.vae_chunk;
    pipeline_          = std::make_unique<Pipeline>(*lm_, vae_.get(), po);
}

// evicts the other big model when the incoming one plus its working set would not fit in vram
void Service::make_room(size_t need_bytes, const std::string & keep_kind) {
    release_scratch();
    // with a helper card the lm and the side models never fight over the same memory
    const bool  split = backend_has_helper(), side = split && keep_kind != "lm";
    HelperScope scope(side);
    if (!backend().has_gpu()) return;
    size_t free_bytes = 0, total_bytes = 0;
    backend_memory(&free_bytes, &total_bytes);
    if (free_bytes >= need_bytes) return;
    // other engines in the process drop their idle models first, ours only go when that was not enough
    if (runo::memory_make_room("yue2", need_bytes, side ? backend_helper_device() : opt_.device) || opt_.keep_loaded) return;
    backend_memory(&free_bytes, &total_bytes);
    if ((!split || side) && keep_kind != "tokenizer" && tokenizer_) {
        LOG_INFO("evicting the audio tokenizer to make room (%.1f GiB free, %.1f GiB needed)", free_bytes / 1073741824.0, need_bytes / 1073741824.0);
        tokenizer_.reset();
        backend_memory(&free_bytes, &total_bytes);
    }
    if ((!split || side) && free_bytes < need_bytes && keep_kind != "transcriber" && transcriber_) {
        LOG_INFO("evicting sheetsage2 to make room (%.1f GiB free, %.1f GiB needed)", free_bytes / 1073741824.0, need_bytes / 1073741824.0);
        transcriber_.reset();
        sheetsage_.reset();
        backend_memory(&free_bytes, &total_bytes);
    }
    if (!split && free_bytes < need_bytes && keep_kind != "lm" && lm_) {
        LOG_INFO("evicting %s to make room (%.1f GiB free, %.1f GiB needed)", lm_name_.c_str(), free_bytes / 1073741824.0, need_bytes / 1073741824.0);
        pipeline_.reset();
        lm_.reset();
        lm_name_.clear();
    }
}

bool Service::ensure_lm(const std::string & name, std::string * err) {
    uses_++;
    const ModelInfo * info = find("lm", name);
    if (!info) {
        if (err) *err = name.empty() ? "no YuE2 model available" : "unknown model '" + name + "'";
        return false;
    }
    if (lm_ && lm_name_ == info->name) return true;
    pipeline_.reset();
    lm_.reset();
    lm_name_.clear();
    size_t kv_bytes = info->kv_slot_bytes * (size_t) opt_.kv_size / (opt_.kv_q8 ? 2 : 1);
    make_room(info->bytes + kv_bytes + ((size_t) 1 << 30), "lm");  // weights, a full kv cache and nar scratch
    auto            model = std::make_unique<MotModel>();
    MotModelOptions mo;
    mo.device = opt_.device;
    if (!model->load(info->path, mo, err)) return false;
    lm_      = std::move(model);
    lm_name_ = info->name;
    rebuild_pipeline();
    return pipeline_->ready(err);
}

bool Service::ensure_vae(bool encoder, const std::string & name, std::string * err) {
    uses_++;
    const ModelInfo * info = find("vae", name.empty() ? vae_name_ : name);
    if (!info && name.empty()) info = find("vae", "");
    if (!info) {
        if (err) *err = name.empty() ? "no VAE model available" : "unknown VAE '" + name + "'";
        return false;
    }
    if (vae_ && vae_name_ == info->name && (!encoder || vae_encoder_)) return true;
    if (vae_ && vae_name_ != info->name) LOG_INFO("switching VAE %s -> %s", vae_name_.c_str(), info->name.c_str());
    auto       vae = std::make_unique<OobleckVae>();
    VaeOptions vo;
    vo.device       = opt_.device;
    vo.load_encoder = encoder;
    HelperScope side;
    if (!vae->load(info->path, vo, err)) return false;
    vae_         = std::move(vae);
    vae_encoder_ = encoder;
    vae_name_    = info->name;
    if (lm_) {
        rebuild_pipeline();
        return pipeline_->ready(err);
    }
    return true;
}

bool Service::ensure_transcriber(const std::string & name, std::string * err) {
    uses_++;
    if (transcriber_ && (name.empty() || name == transcriber_name_)) return true;
    const ModelInfo * info = find("transcriber", name);
    if (!info) {
        if (err) *err = name.empty() ? "no SheetSage2 model available" : "unknown transcriber '" + name + "'";
        return false;
    }
    if (transcriber_) LOG_INFO("switching transcriber %s -> %s", transcriber_name_.c_str(), info->name.c_str());
    transcriber_.reset();
    sheetsage_.reset();
    transcriber_name_ = info->name;
    make_room(info->bytes + ((size_t) 1 << 30), "transcriber");  // weights plus ~0.5 GiB of encoder scratch and caches
    auto                    model = std::make_unique<sheetsage::Model>();
    sheetsage::ModelOptions mo;
    mo.device    = opt_.device;
    mo.n_threads = opt_.n_threads;
    HelperScope side;
    if (!model->load(info->path, mo, err)) return false;
    sheetsage_   = std::move(model);
    transcriber_ = std::make_unique<sheetsage::Transcriber>(*sheetsage_);
    return transcriber_->ready(err);
}

bool Service::ensure_tokenizer(const std::string & name, std::string * err) {
    uses_++;
    if (tokenizer_ && (name.empty() || name == tokenizer_name_)) return true;
    const ModelInfo * info = find("tokenizer", name);
    if (!info) {
        if (err) *err = name.empty() ? "no audio tokenizer model available" : "unknown audio tokenizer '" + name + "'";
        return false;
    }
    if (tokenizer_) LOG_INFO("switching audio tokenizer %s -> %s", tokenizer_name_.c_str(), info->name.c_str());
    tokenizer_.reset();
    tokenizer_name_.clear();
    make_room(info->bytes + ((size_t) 1 << 30), "tokenizer");
    auto                    tok = std::make_unique<audiotok::Tokenizer>();
    sheetsage::ModelOptions mo;
    mo.device    = opt_.device;
    mo.n_threads = opt_.n_threads;
    HelperScope side;
    if (!tok->load(info->path, mo, err)) return false;
    tokenizer_      = std::move(tok);
    tokenizer_name_ = info->name;
    return true;
}

bool Service::tokenize(const Audio & audio, const std::string & name, const std::function<void(int, int)> & progress,
                       const std::function<bool()> & cancelled, std::vector<int32_t> & codes, int * frame_hz, std::string * err) {
    if (!ensure_tokenizer(name, err)) return false;
    release_scratch();
    HelperScope side;
    bool ok = tokenizer_->tokenize(audio, progress, cancelled, codes, err);
    *frame_hz = tokenizer_->frame_hz();
    tokenizer_->release();
    return ok;
}

bool Service::attach_sliders(Request & request, std::string * err) {
    request.active_sliders.clear();
    for (const SliderUse & use : request.sliders) {
        const ModelInfo * info = find("slider", use.name);
        if (!info) {
            if (err) *err = "unknown slider '" + use.name + "'";
            return false;
        }
        std::unique_ptr<Slider> & slot = sliders_[info->name];
        if (!slot) {
            auto s = std::make_unique<Slider>();
            if (!s->load(info->path, err)) return false;
            slot = std::move(s);
        }
        const MotHparams & hp = lm_->hparams();
        const int          n  = (int) slot->layers().size();
        if (n != hp.n_layer && hp.base_layer.empty()) {
            if (err) *err = "slider '" + use.name + "' has " + std::to_string(n) + " layers and the model has " + std::to_string(hp.n_layer) + " with no layer map";
            return false;
        }
        request.active_sliders.push_back(ActiveSlider{ slot.get(), use.strength });
    }
    return true;
}

bool Service::generate(const Request & request, const std::string & lm_name, const Callbacks & cb, RunOutput & out, std::string * err) {
    if (request.stage == "audio" && !ensure_vae(false, request.vae, err)) return false;
    if (!ensure_lm(lm_name, err)) return false;
    Request r = request;
    if (!attach_sliders(r, err)) return false;
    release_scratch();
    bool ok = run_request(*pipeline_, r, cb, out, err);
    pipeline_->release();
    return ok;
}

bool Service::stream_codes(const Request & request, const std::string & lm_name, const Callbacks & cb, std::string * err) {
    if (!cb.feed) {
        if (err) *err = "stream_codes needs a token feed";
        return false;
    }
    std::shared_lock<std::shared_mutex> share(work_);
    int                                 slot = 0;
    {
        std::lock_guard<std::mutex> lock(streams_mu_);
        if (streams_ == 0) {
            if (!ensure_vae(false, request.vae, err) || !ensure_lm(lm_name, err)) return false;
            release_scratch();
        } else {
            // the models cannot change under a stream that is still playing
            const ModelInfo * lm  = find("lm", lm_name);
            const ModelInfo * vae = find("vae", request.vae.empty() ? vae_name_ : request.vae);
            if (!lm_ || !vae_ || !lm || !vae || lm->name != lm_name_ || vae->name != vae_name_) {
                if (err) *err = "another song is streaming through a different yue2 model or vae";
                return false;
            }
            uses_++;
        }
        while (slot < (int) stream_slots_.size() && stream_slots_[(size_t) slot]) slot++;
        if (slot == (int) stream_slots_.size()) stream_slots_.push_back(true);
        else stream_slots_[(size_t) slot] = true;
        streams_++;
    }
    struct Guard {
        std::function<void()> f;
        ~Guard() { f(); }
    } leave{ [this, slot] {
        std::lock_guard<std::mutex> lock(streams_mu_);
        stream_slots_[(size_t) slot] = false;
        if (--streams_ == 0) {
            if (pipeline_) pipeline_->release();
            HelperScope side;
            if (vae_) vae_->release();
        }
        streams_left_++;
        stream_cv_.notify_all();
        uses_++;
    } };
    Request        r  = request;
    if (!r.song.has_abc) r.song.cot = proto::Cot::Off;
    StageOverrides ov = r.overrides();
    ov.stream_slot    = slot;
    // first come first served, so two streams alternate a piece each
    ov.stream_turn = [this](const std::function<void()> & work) {
        std::unique_lock<std::mutex> lock(turn_mu_);
        const uint64_t               ticket = turn_next_++;
        turn_cv_.wait(lock, [&] { return turn_serving_ == ticket; });
        lock.unlock();
        Guard done{ [this] {
            {
                std::lock_guard<std::mutex> l(turn_mu_);
                turn_serving_++;
            }
            turn_cv_.notify_all();
        } };
        work();
    };
    // the last stream still going never parks, it gets one more try with the memory the parked ones gave back
    ov.stream_yield = [this, slot, last_try = false](const CancelFn & cancelled) mutable {
        std::unique_lock<std::mutex> lock(streams_mu_);
        if (streams_ - streams_parked_ <= 1) {
            const bool again = !last_try && streams_ > 1;
            last_try         = true;
            return again;
        }
        LOG_INFO("stream %d does not fit beside the other song, it goes on when that one is done", slot);
        const uint64_t left = streams_left_;
        bool           stop = false;
        streams_parked_++;
        while (streams_left_ == left && !(stop = cancelled && cancelled())) stream_cv_.wait_for(lock, std::chrono::milliseconds(250));
        streams_parked_--;
        return !stop;
    };
    PlanResult plan;
    if (!pipeline_->plan(r.song, ov, cb, plan, err)) return false;
    SemanticResult     sem;
    std::vector<float> latents;
    Audio              audio;
    return pipeline_->stream(r.song, plan, ov, cb, nullptr, 0, sem, latents, audio, err);
}

bool Service::generate_batch(const std::vector<Request> & requests, const std::string & lm_name, const std::vector<Callbacks> & cbs,
                             std::vector<RunOutput> & outs, std::string * err, const ClipDoneFn & on_done) {
    if (requests.empty()) {
        if (err) *err = "empty batch";
        return false;
    }
    if (requests[0].stage == "audio" && !ensure_vae(false, requests[0].vae, err)) return false;
    if (!ensure_lm(lm_name, err)) return false;
    std::vector<Request> rs = requests;
    for (Request & r : rs) {
        if (!attach_sliders(r, err)) return false;
    }
    release_scratch();
    bool ok = run_request_batch(*pipeline_, rs, cbs, outs, err, on_done);
    pipeline_->release();
    return ok;
}

bool Service::transcribe(const Audio & audio, const sheetsage::TranscribeOptions & options, const std::function<void(const sheetsage::Progress &)> & progress,
                         const std::function<bool()> & cancelled, sheetsage::Transcription & result, std::string * err) {
    if (!ensure_transcriber(options.model, err)) return false;
    release_scratch();
    HelperScope side;
    bool ok = transcriber_->ready(err) && transcriber_->analyze(audio, options, progress, cancelled, result, err);
    transcriber_->release();
    return ok;
}

bool Service::vae_encode(const Audio & audio, std::vector<float> & latents, std::string * err) {
    if (!ensure_vae(true, "", err)) return false;
    release_scratch();
    HelperScope side;
    bool ok = vae_->encode(audio, latents, err);
    vae_->release();
    return ok;
}

bool Service::vae_decode(const std::vector<float> & latents, const std::function<bool()> & cancelled, const std::function<void(int, int)> & progress,
                         Audio & out, std::string * err) {
    if (!ensure_vae(false, "", err)) return false;
    release_scratch();
    HelperScope side;
    int core = opt_.vae_chunk;
    if (core <= 0) {
        size_t free_bytes = 0, total_bytes = 0;
        backend_memory(&free_bytes, &total_bytes);
        core = backend().has_gpu() ? vae_->core_frames_for(free_bytes) : 512;
    }
    bool ok = vae_->decode(latents, core, out, cancelled, progress, err);
    vae_->release();
    return ok;
}

nlohmann::json Service::props() const {
    nlohmann::json models = nlohmann::json::object();
    for (const char * kind : { "lm", "vae", "transcriber", "tokenizer", "slider" }) {
        nlohmann::json arr = nlohmann::json::array();
        for (const ModelInfo & m : models_) {
            if (m.kind != kind) continue;
            nlohmann::json e = { { "name", m.name }, { "quant", m.quant }, { "bytes", m.bytes } };
            if (m.kind == "slider") e["label"] = m.label;
            arr.push_back(e);
        }
        models[kind] = arr;
    }
    nlohmann::json devices = nlohmann::json::array();
    for (const DeviceInfo & d : backend_devices()) {
        devices.push_back({ { "name", d.name }, { "description", d.description }, { "type", d.type }, { "memory_free", d.memory_free }, { "memory_total", d.memory_total } });
    }
    return { { "models", models },
             { "loaded", { { "lm", lm_name_ }, { "vae", vae_ != nullptr }, { "transcriber", transcriber_ != nullptr }, { "tokenizer", tokenizer_ != nullptr } } },
             { "backend", backend_ready() ? backend().name() : "" },
             { "helper", backend_helper_device() },
             { "devices", devices },
             { "cli", { { "kv_size", opt_.kv_size }, { "ubatch", opt_.ubatch }, { "kv_type", opt_.kv_q8 ? "q8_0" : "f16" }, { "vae_chunk", opt_.vae_chunk }, { "keep_loaded", opt_.keep_loaded }, { "threads", backend_ready() ? backend_n_threads() : opt_.n_threads } } },
             { "default", request_defaults() } };
}

}  // namespace yue2
