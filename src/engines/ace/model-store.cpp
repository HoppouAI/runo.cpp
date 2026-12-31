// model-store.cpp: centralised ownership of GGML modules.
//
// A single hashmap keyed by ModelKey holds every GPU module the pipelines
// touch. Each entry carries the type-erased pointer, a refcount, and a
// deleter that knows how to free the underlying struct. On require, the
// store either hits the cache (refcount++) or evicts peers (STRICT) and
// loads the module. On release, the refcount drops; in STRICT with
// refcount == 0 the module is unloaded on the spot.
//
// CPU-resident modules (BPE, silence_latent, FSM, DiT metadata) live in a
// separate map with the same keying scheme minus the eviction logic.

#include "model-store.h"

#include "ggml-backend.h"
#include "gguf-weights.h"
#include "timer.h"
#include "../../server/memory.h"

#include <cassert>
#include <cstdlib>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

// Key hashing. Only the fields relevant for this ModelKind participate, so
// pipeline authors cannot accidentally drift a key by leaving a field that
// their kind does not care about at a different default than their peer.
// LM: kind + path + max_seq + n_kv_sets. DiT: kind + path + adapter_path
// + adapter_scale. Everything else: kind + path.
struct ModelKeyHash {
    size_t operator()(const ModelKey & k) const noexcept {
        size_t h = std::hash<int>{}(static_cast<int>(k.kind));
        h ^= std::hash<std::string>{}(k.path) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        if (k.kind == MODEL_LM) {
            h ^= std::hash<int>{}(k.max_seq) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
            h ^= std::hash<int>{}(k.n_kv_sets) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        } else if (k.kind == MODEL_DIT) {
            h ^= std::hash<std::string>{}(k.adapter_path) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
            // adapter_scale: hash the raw bit pattern so 1.0f and 1.00001f are distinct.
            uint32_t bits;
            memcpy(&bits, &k.adapter_scale, sizeof(bits));
            h ^= std::hash<uint32_t>{}(bits) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        }
        return h;
    }
};

struct ModelKeyEq {
    bool operator()(const ModelKey & a, const ModelKey & b) const noexcept {
        if (a.kind != b.kind || a.path != b.path || a.device != b.device) {
            return false;
        }
        if (a.kind == MODEL_LM) {
            return a.max_seq == b.max_seq && a.n_kv_sets == b.n_kv_sets;
        }
        if (a.kind == MODEL_DIT) {
            return a.adapter_path == b.adapter_path && a.adapter_scale == b.adapter_scale;
        }
        return true;
    }
};

// A loaded GPU module. The store owns ptr and calls deleter when unloading.
// bytes is the resident weight buffer size at load time, used for logging
// and future budget-aware scheduling. label is a short human-readable name
// for the same purpose.
struct GpuEntry {
    void * ptr;
    size_t bytes;
    int    refcount;
    void (*deleter)(void *);
    const char * label;
    uint64_t     last_used;
    std::chrono::steady_clock::time_point idle_since;
    bool         helper = false;
};

static thread_local bool t_helper_job = false;

// Reverse lookup: handle pointer -> key, so store_release can find the
// entry from just the pointer without the caller carrying the key around.
using HandleMap = std::unordered_map<void *, ModelKey>;

// CPU-resident entries. No eviction, no refcount. Keyed by path only for
// BPE/silence/FSM/DiTMeta, since those have no other variation.
struct CpuEntry {
    void * ptr;
    void (*deleter)(void *);
};

}  // namespace

void store_helper_job(bool on) {
    t_helper_job = on;
}

struct ModelStore {
    EvictPolicy policy;
    size_t             budget;
    bool               budget_resolved;
    uint64_t           tick;
    ggml_backend_dev_t gpu_dev;
    size_t             reserve[MODEL_VR + 1];

    // real resident size of every key loaded so far, better than the file size guess on reloads
    std::unordered_map<ModelKey, size_t, ModelKeyHash, ModelKeyEq> known_bytes;

    std::unordered_map<ModelKey, GpuEntry, ModelKeyHash, ModelKeyEq> gpu;
    HandleMap                                                        handle_to_key;

    // CPU resident tables. Keyed by source path (LM GGUF for BPE/FSM, DiT
    // GGUF for silence/DiTMeta). Small total footprint, never evicted.
    std::unordered_map<std::string, CpuEntry> bpe_by_path;
    std::unordered_map<std::string, CpuEntry> silence_by_path;
    std::unordered_map<std::string, CpuEntry> fsm_by_path;
    std::unordered_map<std::string, CpuEntry> dit_meta_by_path;

    mutable std::mutex mtx;
};

// Caller holds s->mtx. Evicts every GPU entry whose key does not match the
// one we are about to load. Aborts if any conflicting module still has
// refcount > 0: that would mean two mutually exclusive modules are live at
// once, which violates the contract in STRICT mode.
static void evict_all_except(ModelStore * s, const ModelKey & keep) {
    for (auto it = s->gpu.begin(); it != s->gpu.end();) {
        ModelKeyEq eq;
        if (eq(it->first, keep)) {
            ++it;
            continue;
        }
        GpuEntry & e = it->second;
        if (e.refcount > 0) {
            fprintf(stderr, "[Store] FATAL: evicting %s (refcount=%d) to make room in STRICT mode\n", e.label,
                    e.refcount);
            abort();
        }
        fprintf(stderr, "[Store] Evict %s (%.1f MB)\n", e.label, (float) e.bytes / (1024.0f * 1024.0f));
        s->handle_to_key.erase(e.ptr);
        e.deleter(e.ptr);
        it = s->gpu.erase(it);
    }
}

// auto budget caps resident weights at this share of the gpu, live free memory is checked on top of it
static const double AUTO_BUDGET_SHARE = 0.6;

static void resolve_budget(ModelStore * s) {
    if (s->budget_resolved) {
        return;
    }
    s->budget_resolved = true;
    ggml_backend_load_all();
    size_t total_b = 0;
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            size_t free_b = 0;
            ggml_backend_dev_memory(dev, &free_b, &total_b);
            s->gpu_dev = dev;
            break;
        }
    }
    if (s->budget == 0) {
        s->budget = s->gpu_dev ? (size_t) ((double) total_b * AUTO_BUDGET_SHARE) : SIZE_MAX;
    }
    fprintf(stderr, "[Store] VRAM budget: %.0f MB for resident weights%s\n", (double) s->budget / (1024.0 * 1024.0),
            s->gpu_dev ? "" : " (no gpu found)");
}

static size_t gpu_free(ModelStore * s) {
    if (!s->gpu_dev) {
        return SIZE_MAX;
    }
    size_t free_b = 0, total_b = 0;
    ggml_backend_dev_memory(s->gpu_dev, &free_b, &total_b);
    return free_b;
}

// caller holds s->mtx, the other engines in runo-server drop their idle models when k would not fit beside them
static void room_from_others(ModelStore * s, const ModelKey & k, bool resident = false) {
    size_t need = 0;
    if (!resident) {
        std::error_code ec;
        need = (size_t) std::filesystem::file_size(k.path, ec);
        if (ec) return;
        auto kb = s->known_bytes.find(k);
        if (kb != s->known_bytes.end()) need = kb->second;
        else if (k.kind == MODEL_COND_ENC || k.kind == MODEL_FSQ_TOK || k.kind == MODEL_FSQ_DETOK) need = (std::min)(need, (size_t) 1024 * 1024 * 1024);
    }
    const char * dev = getenv("GGML_BACKEND");
    // a loaded model still needs its working set, and a busy engine gets to finish instead of both spilling
    runo::memory_make_room("ace", need + s->reserve[k.kind] + ((size_t) 512 << 20), dev ? dev : "", 900);
}

// caller holds s->mtx, evicts idle lru modules until k fits the budget and the gpu has its weights plus working mem free
static void make_room(ModelStore * s, const ModelKey & k, bool resident) {
    resolve_budget(s);
    size_t need = 0;
    if (!resident) {
        auto kb = s->known_bytes.find(k);
        if (kb != s->known_bytes.end()) {
            need = kb->second;
        } else {
            std::error_code ec;
            auto            sz = std::filesystem::file_size(k.path, ec);
            need               = ec ? 0 : (size_t) sz;
            // these load a slice of the dit file, so the file size is way off
            if (k.kind == MODEL_COND_ENC || k.kind == MODEL_FSQ_TOK || k.kind == MODEL_FSQ_DETOK) {
                need = (std::min)(need, (size_t) 1024 * 1024 * 1024);
            }
        }
    }
    size_t reserve = s->reserve[k.kind];
    for (;;) {
        size_t weights = 0;
        auto   victim  = s->gpu.end();
        for (auto it = s->gpu.begin(); it != s->gpu.end(); ++it) {
            if (!it->first.device.empty()) {
                continue;
            }
            weights += it->second.bytes;
            if (it->second.refcount == 0 && (victim == s->gpu.end() || it->second.last_used < victim->second.last_used)) {
                victim = it;
            }
        }
        size_t free_b = gpu_free(s);
        if (weights + need <= s->budget && free_b >= need + reserve) {
            return;
        }
        if (victim == s->gpu.end()) {
            fprintf(stderr, "[Store] WARNING: %.0f MB free, wanted %.0f MB, nothing idle left to evict\n",
                    (double) free_b / (1024.0 * 1024.0), (double) (need + reserve) / (1024.0 * 1024.0));
            return;
        }
        GpuEntry & e = victim->second;
        fprintf(stderr, "[Store] Evict %s (%.1f MB), %.0f MB free, wanted %.0f MB\n", e.label,
                (float) e.bytes / (1024.0f * 1024.0f), (double) free_b / (1024.0 * 1024.0),
                (double) (need + reserve) / (1024.0 * 1024.0));
        s->handle_to_key.erase(e.ptr);
        e.deleter(e.ptr);
        s->gpu.erase(victim);
    }
}

void store_set_reserve(ModelStore * s, ModelKind kind, size_t bytes) {
    std::lock_guard<std::mutex> lock(s->mtx);
    s->reserve[kind] = bytes;
}

void store_free_vram(ModelStore * s, size_t bytes) {
    std::lock_guard<std::mutex> lock(s->mtx);
    if (s->policy == EVICT_NEVER) {
        return;
    }
    for (;;) {
        size_t free_b = gpu_free(s);
        if (free_b >= bytes) {
            return;
        }
        auto victim = s->gpu.end();
        for (auto it = s->gpu.begin(); it != s->gpu.end(); ++it) {
            if (it->first.device.empty() && it->second.refcount == 0 && (victim == s->gpu.end() || it->second.last_used < victim->second.last_used)) {
                victim = it;
            }
        }
        if (victim == s->gpu.end()) {
            return;
        }
        GpuEntry & e = victim->second;
        fprintf(stderr, "[Store] Evict %s (%.1f MB), %.0f MB free, wanted %.0f MB\n", e.label,
                (float) e.bytes / (1024.0f * 1024.0f), (double) free_b / (1024.0 * 1024.0),
                (double) bytes / (1024.0 * 1024.0));
        s->handle_to_key.erase(e.ptr);
        e.deleter(e.ptr);
        s->gpu.erase(victim);
    }
}

namespace {

template <typename T>
static T * install_entry(ModelStore *     s,
                         const ModelKey & k,
                         T *              obj,
                         size_t           bytes,
                         const char *     label,
                         void (*deleter)(void *)) {
    GpuEntry e;
    e.ptr      = obj;
    e.bytes    = bytes;
    e.refcount = 1;
    e.deleter  = deleter;
    e.label      = label;
    e.last_used  = ++s->tick;
    e.idle_since = std::chrono::steady_clock::now();
    e.helper     = t_helper_job;
    s->gpu.emplace(k, e);
    s->known_bytes[k] = bytes;
    s->handle_to_key.emplace(obj, k);
    return obj;
}

template <typename T> static T * cache_hit(ModelStore * s, const ModelKey & k) {
    auto it = s->gpu.find(k);
    if (it == s->gpu.end()) {
        return nullptr;
    }
    it->second.refcount++;
    it->second.last_used = ++s->tick;
    if (!t_helper_job) it->second.helper = false;
    return static_cast<T *>(it->second.ptr);
}

}  // namespace

ModelStore * store_create(EvictPolicy policy, size_t budget_bytes) {
    auto * s            = new ModelStore();
    s->policy           = policy;
    s->budget           = budget_bytes;
    s->budget_resolved  = false;
    s->tick             = 0;
    s->gpu_dev          = nullptr;
    const size_t MB     = 1024 * 1024;
    s->reserve[MODEL_LM]          = 2560 * MB;
    s->reserve[MODEL_TEXT_ENC]    = 512 * MB;
    s->reserve[MODEL_COND_ENC]    = 512 * MB;
    s->reserve[MODEL_DIT]         = 3584 * MB;
    s->reserve[MODEL_VAE_ENC]     = 6144 * MB;
    s->reserve[MODEL_VAE_DEC]     = 2560 * MB;
    s->reserve[MODEL_FSQ_TOK]     = 256 * MB;
    s->reserve[MODEL_FSQ_DETOK]   = 256 * MB;
    s->reserve[MODEL_SEP]         = 2048 * MB;
    s->reserve[MODEL_FISSION]     = 2048 * MB;
    s->reserve[MODEL_VR]          = 1280 * MB;
    fprintf(stderr, "[Store] Created (policy=%s)\n",
            policy == EVICT_STRICT ? "STRICT" : (policy == EVICT_NEVER ? "NEVER" : "BUDGET"));
    return s;
}

void store_unload_all(ModelStore * s) {
    if (!s) {
        return;
    }
    std::lock_guard<std::mutex> lock(s->mtx);
    for (auto & kv : s->gpu) {
        fprintf(stderr, "[Store] Unload %s after a failed job\n", kv.second.label);
        kv.second.deleter(kv.second.ptr);
    }
    s->gpu.clear();
    s->handle_to_key.clear();
}

void store_free(ModelStore * s) {
    if (!s) {
        return;
    }
    // GPU modules: release every entry regardless of refcount (shutdown).
    for (auto & kv : s->gpu) {
        GpuEntry & e = kv.second;
        e.deleter(e.ptr);
    }
    s->gpu.clear();
    s->handle_to_key.clear();

    // CPU modules.
    for (auto & kv : s->bpe_by_path) {
        kv.second.deleter(kv.second.ptr);
    }
    for (auto & kv : s->silence_by_path) {
        kv.second.deleter(kv.second.ptr);
    }
    for (auto & kv : s->fsm_by_path) {
        kv.second.deleter(kv.second.ptr);
    }
    for (auto & kv : s->dit_meta_by_path) {
        kv.second.deleter(kv.second.ptr);
    }
    delete s;
}

// Each require_* follows the same shape: lock, check cache, evict if needed,
// load, install entry. The deleter is a plain C function that matches the
// module's free signature, avoiding template plumbing.
static void del_lm(void * p) {
    qw3lm_free(static_cast<Qwen3LM *>(p));
    delete static_cast<Qwen3LM *>(p);
}

static void del_text_enc(void * p) {
    qwen3_free(static_cast<Qwen3GGML *>(p));
    delete static_cast<Qwen3GGML *>(p);
}

static void del_cond_enc(void * p) {
    cond_ggml_free(static_cast<CondGGML *>(p));
    delete static_cast<CondGGML *>(p);
}

static void del_dit(void * p) {
    dit_ggml_free(static_cast<DiTGGML *>(p));
    delete static_cast<DiTGGML *>(p);
}

static void del_vae_enc(void * p) {
    vae_enc_free(static_cast<VAEEncoder *>(p));
    delete static_cast<VAEEncoder *>(p);
}

static void del_vae_dec(void * p) {
    vae_ggml_free(static_cast<VAEGGML *>(p));
    delete static_cast<VAEGGML *>(p);
}

static void del_fsq_tok(void * p) {
    tok_ggml_free(static_cast<TokGGML *>(p));
    delete static_cast<TokGGML *>(p);
}

static void del_fsq_detok(void * p) {
    detok_ggml_free(static_cast<DetokGGML *>(p));
    delete static_cast<DetokGGML *>(p);
}

static void del_sep(void * p) {
    bsr_free(static_cast<BSRModel *>(p));
    delete static_cast<BSRModel *>(p);
}

static void del_fission(void * p) {
    sf_free(static_cast<SFModel *>(p));
    delete static_cast<SFModel *>(p);
}

static void del_vr(void * p) {
    vr_free(static_cast<VRModel *>(p));
    delete static_cast<VRModel *>(p);
}

// Weight buffer size helpers: different modules use different field names
// for their backend buffer. VAE and VAE-Enc expose m->buf directly, every
// other module uses a WeightCtx at m->wctx.buffer. We spell that out per
// module rather than templating, keeps grep-ability and avoids SFINAE.
static size_t bytes_of_lm(const Qwen3LM * m) {
    if (!m) {
        return 0;
    }
    size_t n = m->wctx.buffer ? ggml_backend_buffer_get_size(m->wctx.buffer) : 0;
    n += m->lm_head_buf ? ggml_backend_buffer_get_size(m->lm_head_buf) : 0;
    return n + (m->kv_buf ? ggml_backend_buffer_get_size(m->kv_buf) : 0);
}

static size_t bytes_of_text_enc(const Qwen3GGML * m) {
    return m && m->wctx.buffer ? ggml_backend_buffer_get_size(m->wctx.buffer) : 0;
}

static size_t bytes_of_cond_enc(const CondGGML * m) {
    return m && m->wctx.buffer ? ggml_backend_buffer_get_size(m->wctx.buffer) : 0;
}

static size_t bytes_of_dit(const DiTGGML * m) {
    return m && m->wctx.buffer ? ggml_backend_buffer_get_size(m->wctx.buffer) : 0;
}

static size_t bytes_of_vae_enc(const VAEEncoder * m) {
    return m && m->buf ? ggml_backend_buffer_get_size(m->buf) : 0;
}

static size_t bytes_of_vae_dec(const VAEGGML * m) {
    return m && m->buf ? ggml_backend_buffer_get_size(m->buf) : 0;
}

static size_t bytes_of_fsq_tok(const TokGGML * m) {
    return m && m->wctx.buffer ? ggml_backend_buffer_get_size(m->wctx.buffer) : 0;
}

static size_t bytes_of_fsq_detok(const DetokGGML * m) {
    return m && m->wctx.buffer ? ggml_backend_buffer_get_size(m->wctx.buffer) : 0;
}

Qwen3LM * store_require_lm(ModelStore * s, const ModelKey & k) {
    std::lock_guard<std::mutex> lock(s->mtx);
    if (auto * hit = cache_hit<Qwen3LM>(s, k)) {
        if (s->policy == EVICT_BUDGET) {
            make_room(s, k, true);
        }
        room_from_others(s, k, true);
        return hit;
    }
    if (s->policy == EVICT_STRICT) {
        evict_all_except(s, k);
    } else if (s->policy == EVICT_BUDGET) {
        make_room(s, k, false);
    }
    room_from_others(s, k);
    Timer     t;
    Qwen3LM * m = new Qwen3LM();
    if (!qw3lm_load(m, k.path.c_str(), k.max_seq, k.n_kv_sets)) {
        delete m;
        return nullptr;
    }
    install_entry(s, k, m, bytes_of_lm(m), "LM", del_lm);
    fprintf(stderr, "[Store] Load LM: %.0f ms\n", t.ms());
    return m;
}

Qwen3GGML * store_require_text_enc(ModelStore * s, const ModelKey & k) {
    std::lock_guard<std::mutex> lock(s->mtx);
    if (auto * hit = cache_hit<Qwen3GGML>(s, k)) {
        if (s->policy == EVICT_BUDGET) {
            make_room(s, k, true);
        }
        room_from_others(s, k, true);
        return hit;
    }
    if (s->policy == EVICT_STRICT) {
        evict_all_except(s, k);
    } else if (s->policy == EVICT_BUDGET) {
        make_room(s, k, false);
    }
    room_from_others(s, k);
    Timer       t;
    Qwen3GGML * m = new Qwen3GGML();
    if (!qwen3_load_text_encoder(m, k.path.c_str())) {
        delete m;
        return nullptr;
    }
    install_entry(s, k, m, bytes_of_text_enc(m), "TextEnc", del_text_enc);
    fprintf(stderr, "[Store] Load TextEnc: %.0f ms\n", t.ms());
    return m;
}

CondGGML * store_require_cond_enc(ModelStore * s, const ModelKey & k) {
    std::lock_guard<std::mutex> lock(s->mtx);
    if (auto * hit = cache_hit<CondGGML>(s, k)) {
        if (s->policy == EVICT_BUDGET) {
            make_room(s, k, true);
        }
        room_from_others(s, k, true);
        return hit;
    }
    if (s->policy == EVICT_STRICT) {
        evict_all_except(s, k);
    } else if (s->policy == EVICT_BUDGET) {
        make_room(s, k, false);
    }
    room_from_others(s, k);
    Timer      t;
    CondGGML * m = new CondGGML();
    if (!cond_ggml_load(m, k.path.c_str())) {
        delete m;
        return nullptr;
    }
    install_entry(s, k, m, bytes_of_cond_enc(m), "CondEnc", del_cond_enc);
    fprintf(stderr, "[Store] Load CondEnc: %.0f ms\n", t.ms());
    return m;
}

DiTGGML * store_require_dit(ModelStore * s, const ModelKey & k) {
    std::lock_guard<std::mutex> lock(s->mtx);
    if (auto * hit = cache_hit<DiTGGML>(s, k)) {
        if (s->policy == EVICT_BUDGET) {
            make_room(s, k, true);
        }
        room_from_others(s, k, true);
        return hit;
    }
    if (s->policy == EVICT_STRICT) {
        evict_all_except(s, k);
    } else if (s->policy == EVICT_BUDGET) {
        make_room(s, k, false);
    }
    room_from_others(s, k);
    Timer        t;
    DiTGGML *    m       = new DiTGGML();
    const char * adapter = k.adapter_path.empty() ? nullptr : k.adapter_path.c_str();
    if (!dit_ggml_load(m, k.path.c_str(), adapter, k.adapter_scale)) {
        delete m;
        return nullptr;
    }
    install_entry(s, k, m, bytes_of_dit(m), "DiT", del_dit);
    fprintf(stderr, "[Store] Load DiT: %.0f ms\n", t.ms());
    return m;
}

VAEEncoder * store_require_vae_enc(ModelStore * s, const ModelKey & k) {
    std::lock_guard<std::mutex> lock(s->mtx);
    if (auto * hit = cache_hit<VAEEncoder>(s, k)) {
        if (s->policy == EVICT_BUDGET) {
            make_room(s, k, true);
        }
        room_from_others(s, k, true);
        return hit;
    }
    if (s->policy == EVICT_STRICT) {
        evict_all_except(s, k);
    } else if (s->policy == EVICT_BUDGET) {
        make_room(s, k, false);
    }
    room_from_others(s, k);
    Timer        t;
    VAEEncoder * m = new VAEEncoder();
    vae_enc_load(m, k.path.c_str());  // exit(1) on failure, returns void
    install_entry(s, k, m, bytes_of_vae_enc(m), "VAE-Enc", del_vae_enc);
    fprintf(stderr, "[Store] Load VAE-Enc: %.0f ms\n", t.ms());
    return m;
}

VAEGGML * store_require_vae_dec(ModelStore * s, const ModelKey & k) {
    std::lock_guard<std::mutex> lock(s->mtx);
    if (auto * hit = cache_hit<VAEGGML>(s, k)) {
        if (s->policy == EVICT_BUDGET) {
            make_room(s, k, true);
        }
        room_from_others(s, k, true);
        return hit;
    }
    if (s->policy == EVICT_STRICT) {
        evict_all_except(s, k);
    } else if (s->policy == EVICT_BUDGET) {
        make_room(s, k, false);
    }
    room_from_others(s, k);
    Timer     t;
    VAEGGML * m = new VAEGGML();
    vae_ggml_load(m, k.path.c_str());  // exit(1) on failure, returns void
    install_entry(s, k, m, bytes_of_vae_dec(m), "VAE-Dec", del_vae_dec);
    fprintf(stderr, "[Store] Load VAE-Dec: %.0f ms\n", t.ms());
    return m;
}

TokGGML * store_require_fsq_tok(ModelStore * s, const ModelKey & k) {
    std::lock_guard<std::mutex> lock(s->mtx);
    if (auto * hit = cache_hit<TokGGML>(s, k)) {
        if (s->policy == EVICT_BUDGET) {
            make_room(s, k, true);
        }
        room_from_others(s, k, true);
        return hit;
    }
    if (s->policy == EVICT_STRICT) {
        evict_all_except(s, k);
    } else if (s->policy == EVICT_BUDGET) {
        make_room(s, k, false);
    }
    room_from_others(s, k);
    Timer     t;
    TokGGML * m = new TokGGML();
    if (!tok_ggml_load(m, k.path.c_str())) {
        delete m;
        return nullptr;
    }
    install_entry(s, k, m, bytes_of_fsq_tok(m), "FSQ-Tok", del_fsq_tok);
    fprintf(stderr, "[Store] Load FSQ-Tok: %.0f ms\n", t.ms());
    return m;
}

DetokGGML * store_require_fsq_detok(ModelStore * s, const ModelKey & k) {
    std::lock_guard<std::mutex> lock(s->mtx);
    if (auto * hit = cache_hit<DetokGGML>(s, k)) {
        if (s->policy == EVICT_BUDGET) {
            make_room(s, k, true);
        }
        room_from_others(s, k, true);
        return hit;
    }
    if (s->policy == EVICT_STRICT) {
        evict_all_except(s, k);
    } else if (s->policy == EVICT_BUDGET) {
        make_room(s, k, false);
    }
    room_from_others(s, k);
    Timer       t;
    DetokGGML * m = new DetokGGML();
    if (!detok_ggml_load(m, k.path.c_str())) {
        delete m;
        return nullptr;
    }
    install_entry(s, k, m, bytes_of_fsq_detok(m), "FSQ-Detok", del_fsq_detok);
    fprintf(stderr, "[Store] Load FSQ-Detok: %.0f ms\n", t.ms());
    return m;
}

// a borrowed card was already checked for room, nothing gets pushed out for a split there
static void sep_room(ModelStore * s, const ModelKey & k, bool resident) {
    if (!k.device.empty()) {
        return;
    }
    if (s->policy == EVICT_BUDGET) {
        make_room(s, k, resident);
    } else if (s->policy == EVICT_STRICT && !resident) {
        evict_all_except(s, k);
    }
    room_from_others(s, k, resident);
}

struct OnDevice {
    explicit OnDevice(const std::string & device) { t_backend_device = device; }
    ~OnDevice() { t_backend_device.clear(); }
};

BSRModel * store_require_sep(ModelStore * s, const ModelKey & k) {
    std::lock_guard<std::mutex> lock(s->mtx);
    if (auto * hit = cache_hit<BSRModel>(s, k)) {
        sep_room(s, k, true);
        return hit;
    }
    sep_room(s, k, false);
    OnDevice   on(k.device);
    Timer      t;
    BSRModel * m = new BSRModel();
    if (!bsr_load(m, k.path.c_str())) {
        bsr_free(m);
        delete m;
        return nullptr;
    }
    install_entry(s, k, m, bsr_weight_bytes(m), "Sep", del_sep);
    fprintf(stderr, "[Store] Load Sep: %.0f ms\n", t.ms());
    return m;
}

SFModel * store_require_fission(ModelStore * s, const ModelKey & k) {
    std::lock_guard<std::mutex> lock(s->mtx);
    if (auto * hit = cache_hit<SFModel>(s, k)) {
        sep_room(s, k, true);
        return hit;
    }
    sep_room(s, k, false);
    OnDevice  on(k.device);
    Timer     t;
    SFModel * m = new SFModel();
    if (!sf_load(m, k.path.c_str())) {
        sf_free(m);
        delete m;
        return nullptr;
    }
    install_entry(s, k, m, sf_weight_bytes(m), "Fission", del_fission);
    fprintf(stderr, "[Store] Load Fission: %.0f ms\n", t.ms());
    return m;
}

VRModel * store_require_vr(ModelStore * s, const ModelKey & k) {
    std::lock_guard<std::mutex> lock(s->mtx);
    if (auto * hit = cache_hit<VRModel>(s, k)) {
        sep_room(s, k, true);
        return hit;
    }
    sep_room(s, k, false);
    OnDevice  on(k.device);
    Timer     t;
    VRModel * m = new VRModel();
    if (!vr_load(m, k.path.c_str())) {
        vr_free(m);
        delete m;
        return nullptr;
    }
    install_entry(s, k, m, vr_weight_bytes(m), "VR", del_vr);
    fprintf(stderr, "[Store] Load VR: %.0f ms\n", t.ms());
    return m;
}

void store_release(ModelStore * s, void * handle) {
    if (!s || !handle) {
        return;
    }
    std::lock_guard<std::mutex> lock(s->mtx);
    auto                        hit = s->handle_to_key.find(handle);
    if (hit == s->handle_to_key.end()) {
        fprintf(stderr, "[Store] WARNING: release of unknown handle %p\n", handle);
        return;
    }
    auto gpu_it = s->gpu.find(hit->second);
    if (gpu_it == s->gpu.end()) {
        fprintf(stderr, "[Store] WARNING: release of handle %p whose entry is gone\n", handle);
        s->handle_to_key.erase(hit);
        return;
    }
    GpuEntry & e = gpu_it->second;
    assert(e.refcount > 0);
    e.refcount--;
    if (e.refcount == 0) {
        e.idle_since = std::chrono::steady_clock::now();
    }
    if (e.refcount == 0 && s->policy == EVICT_STRICT) {
        fprintf(stderr, "[Store] Unload %s (%.1f MB)\n", e.label, (float) e.bytes / (1024.0f * 1024.0f));
        e.deleter(e.ptr);
        s->handle_to_key.erase(hit);
        s->gpu.erase(gpu_it);
    }
}

// Each accessor has the same shape: lookup, load on miss, return cached
// pointer. Deleter is a lightweight lambda since these types are simple.
BPETokenizer * store_bpe(ModelStore * s, const char * lm_path) {
    std::lock_guard<std::mutex> lock(s->mtx);
    std::string                 key = lm_path ? lm_path : "";
    auto                        it  = s->bpe_by_path.find(key);
    if (it != s->bpe_by_path.end()) {
        return static_cast<BPETokenizer *>(it->second.ptr);
    }
    auto * bpe = new BPETokenizer();
    if (!load_bpe_from_gguf(bpe, lm_path)) {
        delete bpe;
        return nullptr;
    }
    CpuEntry e;
    e.ptr     = bpe;
    e.deleter = [](void * p) {
        delete static_cast<BPETokenizer *>(p);
    };
    s->bpe_by_path.emplace(key, e);
    return bpe;
}

const float * store_silence(ModelStore * s, const char * dit_path) {
    std::lock_guard<std::mutex> lock(s->mtx);
    std::string                 key = dit_path ? dit_path : "";
    auto                        it  = s->silence_by_path.find(key);
    if (it != s->silence_by_path.end()) {
        return static_cast<const std::vector<float> *>(it->second.ptr)->data();
    }
    GGUFModel gf = {};
    if (!gf_load(&gf, dit_path)) {
        fprintf(stderr, "[Store] FATAL: silence cannot open %s\n", dit_path);
        return nullptr;
    }
    const void * sl = gf_get_data(gf, "silence_latent");
    if (!sl) {
        fprintf(stderr, "[Store] FATAL: silence_latent not found in %s\n", dit_path);
        gf_close(&gf);
        return nullptr;
    }
    auto * vec = new std::vector<float>(15000 * 64);
    memcpy(vec->data(), sl, 15000 * 64 * sizeof(float));
    gf_close(&gf);

    CpuEntry e;
    e.ptr     = vec;
    e.deleter = [](void * p) {
        delete static_cast<std::vector<float> *>(p);
    };
    s->silence_by_path.emplace(key, e);
    return vec->data();
}

MetadataFSM * store_fsm(ModelStore * s, const char * lm_path, int vocab_size) {
    // BPE must exist first: FSM is built from the BPE + vocab_size.
    BPETokenizer * bpe = store_bpe(s, lm_path);
    if (!bpe) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(s->mtx);
    std::string                 key = lm_path ? lm_path : "";
    auto                        it  = s->fsm_by_path.find(key);
    if (it != s->fsm_by_path.end()) {
        return static_cast<MetadataFSM *>(it->second.ptr);
    }
    auto * fsm = new MetadataFSM();
    fsm->init(*bpe, vocab_size);
    CpuEntry e;
    e.ptr     = fsm;
    e.deleter = [](void * p) {
        delete static_cast<MetadataFSM *>(p);
    };
    s->fsm_by_path.emplace(key, e);
    return fsm;
}

const DiTMeta * store_dit_meta(ModelStore * s, const char * dit_path) {
    std::lock_guard<std::mutex> lock(s->mtx);
    std::string                 key = dit_path ? dit_path : "";
    auto                        it  = s->dit_meta_by_path.find(key);
    if (it != s->dit_meta_by_path.end()) {
        return static_cast<const DiTMeta *>(it->second.ptr);
    }
    auto * meta = new DiTMeta();
    if (!dit_ggml_load_config(&meta->cfg, dit_path)) {
        fprintf(stderr, "[Store] FATAL: DiT config cannot open %s\n", dit_path);
        delete meta;
        return nullptr;
    }
    GGUFModel gf = {};
    if (!gf_load(&gf, dit_path)) {
        fprintf(stderr, "[Store] FATAL: DiT cannot reopen %s for metadata\n", dit_path);
        delete meta;
        return nullptr;
    }
    meta->is_turbo = gf_get_bool(gf, "acestep.is_turbo");

    // silence_latent: [15000, 64] f32, also accessible via store_silence for
    // callers that only need the pointer. Cached here too so DiTMeta is
    // self-contained.
    const void * sl = gf_get_data(gf, "silence_latent");
    if (!sl) {
        fprintf(stderr, "[Store] FATAL: silence_latent not found in %s\n", dit_path);
        gf_close(&gf);
        delete meta;
        return nullptr;
    }
    meta->silence_full.resize(15000 * 64);
    memcpy(meta->silence_full.data(), sl, 15000 * 64 * sizeof(float));

    // null_condition_emb: present on some variants, absent on others.
    struct ggml_tensor * nce_meta = ggml_get_tensor(gf.meta, "null_condition_emb");
    if (nce_meta) {
        int          emb_n = (int) ggml_nelements(nce_meta);
        const void * raw   = gf_get_data(gf, "null_condition_emb");
        meta->null_cond_cpu.resize(emb_n);
        if (nce_meta->type == GGML_TYPE_BF16) {
            const uint16_t * src = (const uint16_t *) raw;
            for (int i = 0; i < emb_n; i++) {
                uint32_t w = (uint32_t) src[i] << 16;
                memcpy(&meta->null_cond_cpu[i], &w, 4);
            }
        } else if (nce_meta->type == GGML_TYPE_F32) {
            memcpy(meta->null_cond_cpu.data(), raw, emb_n * sizeof(float));
        } else {
            fprintf(stderr, "[Store] FATAL: null_condition_emb unexpected type %d\n", nce_meta->type);
            gf_close(&gf);
            delete meta;
            return nullptr;
        }
    }
    gf_close(&gf);

    CpuEntry e;
    e.ptr     = meta;
    e.deleter = [](void * p) {
        delete static_cast<DiTMeta *>(p);
    };
    s->dit_meta_by_path.emplace(key, e);
    return meta;
}

size_t store_vram_bytes(const ModelStore * s) {
    if (!s) {
        return 0;
    }
    std::lock_guard<std::mutex> lock(s->mtx);
    size_t                      total = 0;
    for (const auto & kv : s->gpu) {
        total += kv.second.bytes;
    }
    return total;
}

static int unload_idle_locked(ModelStore * s, double idle_seconds);

int store_unload_idle(ModelStore * s, double idle_seconds) {
    if (!s || idle_seconds <= 0) {
        return 0;
    }
    std::lock_guard<std::mutex> lock(s->mtx);
    return unload_idle_locked(s, idle_seconds);
}

int store_release_idle(ModelStore * s) {
    if (!s) {
        return 0;
    }
    std::unique_lock<std::mutex> lock(s->mtx, std::try_to_lock);
    return lock.owns_lock() ? unload_idle_locked(s, 0.001) : 0;
}

int store_drop_helpers(ModelStore * s) {
    if (!s || s->policy == EVICT_NEVER) {
        return 0;
    }
    std::lock_guard<std::mutex> lock(s->mtx);
    int    n     = 0;
    size_t freed = 0;
    for (auto it = s->gpu.begin(); it != s->gpu.end();) {
        GpuEntry & e = it->second;
        if (!e.helper || e.refcount > 0) {
            ++it;
            continue;
        }
        n++;
        freed += e.bytes;
        s->handle_to_key.erase(e.ptr);
        e.deleter(e.ptr);
        it = s->gpu.erase(it);
    }
    if (n > 0) {
        fprintf(stderr, "[Store] Helper job done: %d module%s, %.1f MB freed\n", n, n == 1 ? "" : "s", (double) freed / (1024.0 * 1024.0));
    }
    return n;
}

bool store_busy(ModelStore * s) {
    if (!s) {
        return false;
    }
    std::unique_lock<std::mutex> lock(s->mtx, std::try_to_lock);
    if (!lock.owns_lock()) {
        return true;
    }
    for (auto & kv : s->gpu) {
        if (kv.second.refcount > 0) {
            return true;
        }
    }
    return false;
}

static int unload_idle_locked(ModelStore * s, double idle_seconds) {
    auto   now   = std::chrono::steady_clock::now();
    int    n     = 0;
    size_t freed = 0;
    for (auto it = s->gpu.begin(); it != s->gpu.end();) {
        GpuEntry & e = it->second;
        if (e.refcount > 0 || std::chrono::duration<double>(now - e.idle_since).count() < idle_seconds) {
            ++it;
            continue;
        }
        n++;
        freed += e.bytes;
        s->handle_to_key.erase(e.ptr);
        e.deleter(e.ptr);
        it = s->gpu.erase(it);
    }
    if (n > 0) {
        fprintf(stderr, "[Store] Idle unload: %d module%s, %.1f MB freed\n", n, n == 1 ? "" : "s",
                (double) freed / (1024.0 * 1024.0));
    }
    return n;
}

int store_gpu_module_count(const ModelStore * s) {
    if (!s) {
        return 0;
    }
    std::lock_guard<std::mutex> lock(s->mtx);
    return (int) s->gpu.size();
}
