#include "yue2/model.h"

#include "common/backend.h"
#include "common/log.h"

#include "json/json.hpp"

namespace yue2 {

using json = nlohmann::json;

namespace {

void read_sampling(const json & j, Sampling & s) {
    s.temperature        = j.value("temperature", s.temperature);
    s.top_p              = j.value("top_p", s.top_p);
    s.top_k              = j.value("top_k", s.top_k);
    s.repetition_penalty = j.value("repetition_penalty", s.repetition_penalty);
    s.penalty_window     = j.value("penalty_window", s.penalty_window);
    s.min_tokens         = j.value("min_tokens", s.min_tokens);
    s.max_tokens         = j.value("max_tokens", s.max_tokens);
}

}  // namespace

bool MotModel::read_hparams(const GgufFile & file, std::string * err) {
    if (file.arch() != "yue2") {
        if (err) *err = file.path() + " is not a yue2 GGUF (arch " + file.arch() + ")";
        return false;
    }
    hp_.n_layer    = (int) file.get_int("yue2.block_count", hp_.n_layer);
    hp_.n_embd     = (int) file.get_int("yue2.embedding_length", hp_.n_embd);
    hp_.n_head     = (int) file.get_int("yue2.attention.head_count", hp_.n_head);
    hp_.n_head_kv  = (int) file.get_int("yue2.attention.head_count_kv", hp_.n_head_kv);
    hp_.head_dim   = (int) file.get_int("yue2.attention.key_length", hp_.head_dim);
    hp_.n_ff       = (int) file.get_int("yue2.feed_forward_length", hp_.n_ff);
    hp_.n_vocab    = (int) file.get_int("yue2.vocab_size", hp_.n_vocab);
    hp_.n_ctx      = (int) file.get_int("yue2.context_length", hp_.n_ctx);
    hp_.latent_dim = (int) file.get_int("yue2.latent_dim", hp_.latent_dim);
    hp_.max_latent = (int) file.get_int("yue2.max_latent_frames", hp_.max_latent);
    hp_.rms_eps    = (float) file.get_float("yue2.attention.layer_norm_rms_epsilon", hp_.rms_eps);
    hp_.rope_base  = (float) file.get_float("yue2.rope.freq_base", hp_.rope_base);
    hp_.time_shift = (float) file.get_float("yue2.timestep_shift", hp_.time_shift);
    hp_.base_layer.clear();
    for (int64_t b : file.get_int_array("yue2.base_layers")) hp_.base_layer.push_back((int) b);
    if (!hp_.base_layer.empty() && (int) hp_.base_layer.size() != hp_.n_layer) {
        if (err) *err = file.path() + ": base_layers has " + std::to_string(hp_.base_layer.size()) + " entries for " + std::to_string(hp_.n_layer) + " layers";
        return false;
    }
    return true;
}

bool MotModel::read_generation_config(const GgufFile & file) {
    std::string text = file.get_string("yue2.generation_config", "");
    if (text.empty()) {
        return true;
    }
    json j = json::parse(text, nullptr, false);
    if (j.is_discarded()) {
        LOG_WARN("generation_config in gguf is not valid json, using defaults");
        return false;
    }
    if (j.contains("abc")) read_sampling(j["abc"], gen_.abc);
    if (j.contains("semantic")) read_sampling(j["semantic"], gen_.semantic);
    gen_.ode_steps = j.value("ode_steps", gen_.ode_steps);
    gen_.context   = j.value("context", gen_.context);
    return true;
}

void MotModel::load_path(const GgufFile & file, const std::string & prefix, MotPath & p) {
    p.attn_norm = store_->add(file, prefix + "attn_norm.weight", GGML_TYPE_F32);
    p.wq        = store_->add(file, prefix + "attn_q.weight");
    p.wk        = store_->add(file, prefix + "attn_k.weight");
    p.wv        = store_->add(file, prefix + "attn_v.weight");
    p.wo        = store_->add(file, prefix + "attn_output.weight");
    p.q_norm    = store_->add(file, prefix + "attn_q_norm.weight", GGML_TYPE_F32);
    p.k_norm    = store_->add(file, prefix + "attn_k_norm.weight", GGML_TYPE_F32);
    p.ffn_norm  = store_->add(file, prefix + "ffn_norm.weight", GGML_TYPE_F32);
    p.ffn_gate  = store_->add(file, prefix + "ffn_gate.weight");
    p.ffn_up    = store_->add(file, prefix + "ffn_up.weight");
    p.ffn_down  = store_->add(file, prefix + "ffn_down.weight");
}

bool MotModel::load(const std::string & path, const MotModelOptions & options, std::string * err) {
    GgufFile file;
    if (!file.open(path, err)) {
        return false;
    }
    if (!read_hparams(file, err)) {
        return false;
    }
    read_generation_config(file);
    if (!tokenizer_.load_tiktoken(file.get_string("yue2.tokenizer.tiktoken", ""), err)) {
        return false;
    }
    tokenizer_.add_special(proto::EOD, "<|endoftext|>");
    tokenizer_.add_special(proto::ABC_START, "<abc>");
    tokenizer_.add_special(proto::ABC_END, "</abc>");
    BackendOptions be_opts;
    be_opts.device = options.device;
    if (!backend_init(be_opts, err)) {
        return false;
    }
    path_ = path;
    store_ = std::make_unique<WeightStore>((size_t) hp_.n_layer * 24 + 16);
    token_embd  = store_->add(file, "token_embd.weight");
    output_norm = store_->add(file, "output_norm.weight", GGML_TYPE_F32);
    output      = store_->add(file, "output.weight");
    layers_.assign((size_t) hp_.n_layer, MotLayer{});
    for (int i = 0; i < hp_.n_layer; i++) {
        std::string prefix = "blk." + std::to_string(i) + ".";
        load_path(file, prefix, layers_[(size_t) i].ar);
        if (options.load_nar) {
            load_path(file, prefix + "nar_", layers_[(size_t) i].nar);
        }
    }
    if (options.load_nar) {
        nar_in     = store_->add(file, "nar_in.weight", GGML_TYPE_F32);
        nar_in_b   = store_->add(file, "nar_in.bias", GGML_TYPE_F32);
        nar_out    = store_->add(file, "nar_out.weight", GGML_TYPE_F32);
        nar_out_b  = store_->add(file, "nar_out.bias", GGML_TYPE_F32);
        time_in    = store_->add(file, "nar_time_in.weight", GGML_TYPE_F32);
        time_in_b  = store_->add(file, "nar_time_in.bias", GGML_TYPE_F32);
        time_out   = store_->add(file, "nar_time_out.weight", GGML_TYPE_F32);
        time_out_b = store_->add(file, "nar_time_out.bias", GGML_TYPE_F32);
    }
    if (!store_->alloc(backend().main(), err)) {
        return false;
    }
    LOG_INFO("yue2 model: %d layers, ctx %d, %.2f GiB of weights", hp_.n_layer, hp_.n_ctx, (double) store_->bytes() / (1 << 30));
    return true;
}

}  // namespace yue2
