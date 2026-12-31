#pragma once

#include "audiotok/tokenizer.h"
#include "sheetsage/exports.h"
#include "sheetsage/model.h"
#include "sheetsage/transcribe.h"
#include "vae/oobleck.h"
#include "yue2/model.h"
#include "yue2/pipeline.h"
#include "yue2/runner.h"

#include "json/json.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <vector>

namespace yue2 {

struct ServiceOptions {
    std::string              device;
    std::string              helper_device;  // vae, sheetsage2 and the audio tokenizer go here when set
    int                      n_threads   = 0;
    int                      kv_size     = 24576;
    int                      ubatch      = 1024;
    bool                     kv_q8       = false;
    int                      vae_chunk   = 0;
    bool                     keep_loaded = false;  // never evict weights to make room for another model
    std::vector<std::string> model_paths;          // explicit gguf files, any kind
    std::vector<std::string> model_dirs;           // scanned for *.gguf
};

struct ModelInfo {
    std::string name;  // file stem
    std::string path;
    std::string kind;  // lm, vae, transcriber, tokenizer, slider
    std::string label;  // slider only, the name shown in a UI
    std::string arch;
    std::string quant;
    size_t      bytes         = 0;
    size_t      kv_slot_bytes = 0;  // lm only, f16 k+v per cached token
};

// Owns every model and serialises GPU work; shared by the C API and the server.
class Service {
  public:
    bool init(const ServiceOptions & options, std::string * err);
    bool add_model(const std::string & path, std::string * err);
    bool scan_dir(const std::string & dir, std::string * err);
    void preload(const std::string & lm_name);
    void unload_all();

    const std::vector<ModelInfo> & models() const { return models_; }
    const ModelInfo *              find(const std::string & kind, const std::string & name) const;
    nlohmann::json                 props() const;

    bool generate(const Request & request, const std::string & lm_name, const Callbacks & cb, RunOutput & out, std::string * err);
    // renders codec tokens fed by another engine, several of these share the engine and take turns piece by piece, other work waits for all of them
    bool stream_codes(const Request & request, const std::string & lm_name, const Callbacks & cb, std::string * err);
    bool generate_batch(const std::vector<Request> & requests, const std::string & lm_name, const std::vector<Callbacks> & cbs, std::vector<RunOutput> & outs,
                        std::string * err, const ClipDoneFn & on_done = {});
    bool transcribe(const Audio & audio, const sheetsage::TranscribeOptions & options, const std::function<void(const sheetsage::Progress &)> & progress,
                    const std::function<bool()> & cancelled, sheetsage::Transcription & result, std::string * err);
    // name picks a tokenizer gguf, empty keeps the loaded one or takes the first found
    bool tokenize(const Audio & audio, const std::string & name, const std::function<void(int, int)> & progress, const std::function<bool()> & cancelled,
                  std::vector<int32_t> & codes, int * frame_hz, std::string * err);
    const std::string & tokenizer_name() const { return tokenizer_name_; }
    const std::string & transcriber_name() const { return transcriber_name_; }
    bool vae_encode(const Audio & audio, std::vector<float> & latents, std::string * err);
    bool vae_decode(const std::vector<float> & latents, const std::function<bool()> & cancelled, const std::function<void(int, int)> & progress,
                    Audio & out, std::string * err);

    // the tokenizer and sheetsage only help prepare a song, they leave once the job is done unless everything is kept
    void drop_helpers();

    const ServiceOptions & options() const { return opt_; }
    std::shared_mutex &    work_mutex() { return work_; }
    uint64_t               uses() const { return uses_.load(); }  // goes up with every job, the idle unloader watches it
    bool                   any_loaded() const { return lm_ || vae_ || transcriber_ || tokenizer_; }
    const sheetsage::Vocab & transcriber_vocab() const { return sheetsage_->vocab(); }  // valid after a transcribe

  private:
    bool ensure_lm(const std::string & name, std::string * err);
    bool ensure_vae(bool encoder, const std::string & name, std::string * err);
    bool ensure_transcriber(const std::string & name, std::string * err);
    bool ensure_tokenizer(const std::string & name, std::string * err);
    bool attach_sliders(Request & request, std::string * err);
    void make_room(size_t need_bytes, const std::string & keep_kind);
    void release_scratch();
    void rebuild_pipeline();

    ServiceOptions         opt_;
    std::vector<ModelInfo> models_;
    std::shared_mutex      work_;  // jobs hold it alone, fed streams share it
    std::atomic<uint64_t>  uses_{ 0 };
    std::mutex             streams_mu_;
    std::vector<bool>      stream_slots_;
    int                    streams_ = 0;
    int                    streams_parked_ = 0;  // waiting for another stream to give its memory back
    uint64_t               streams_left_   = 0;
    std::condition_variable stream_cv_;
    std::mutex             turn_mu_;
    std::condition_variable turn_cv_;
    uint64_t               turn_next_    = 0;
    uint64_t               turn_serving_ = 0;

    std::unique_ptr<MotModel>              lm_;
    std::string                            lm_name_;
    std::unique_ptr<Pipeline>              pipeline_;
    std::unique_ptr<OobleckVae>            vae_;
    bool                                   vae_encoder_ = false;
    std::string                            vae_name_;
    std::unique_ptr<sheetsage::Model>      sheetsage_;
    std::unique_ptr<sheetsage::Transcriber> transcriber_;
    std::string                             transcriber_name_;
    std::unique_ptr<audiotok::Tokenizer>    tokenizer_;
    std::string                             tokenizer_name_;
    std::map<std::string, std::unique_ptr<Slider>> sliders_;  // tiny, kept once loaded
};

}  // namespace yue2
