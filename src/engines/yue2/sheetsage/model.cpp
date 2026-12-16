#include "sheetsage/model.h"

#include "common/backend.h"
#include "common/log.h"

#include <algorithm>
#include <cstring>

namespace yue2::sheetsage {

namespace {

const char * ARCH      = "sheetsage2";
const char * MERT_ARCH = "mert2";

}  // namespace

bool Model::read_hparams(const GgufFile & file, std::string * err) {
    if (file.arch() != ARCH && file.arch() != MERT_ARCH) {
        if (err) *err = file.path() + " is not a sheetsage2 GGUF (arch " + file.arch() + ")";
        return false;
    }
    backbone_only_ = file.arch() == MERT_ARCH;
    const std::string prefix = file.arch() + ".";
    auto key = [&](const char * suffix) { return prefix + suffix; };
    hp_.sample_rate    = (int) file.get_int(key("sample_rate"), hp_.sample_rate);
    hp_.dec_embd       = (int) file.get_int(key("hidden_size"), hp_.dec_embd);
    hp_.dec_layers     = (int) file.get_int(key("decoder_layers"), hp_.dec_layers);
    hp_.dec_heads      = (int) file.get_int(key("decoder_heads"), hp_.dec_heads);
    hp_.dec_ff         = (int) file.get_int(key("decoder_ffn"), hp_.dec_ff);
    hp_.max_output_len = (int) file.get_int(key("max_output_seq_len"), hp_.max_output_len);
    hp_.time_hz        = (int) file.get_int(key("time_hz"), hp_.time_hz);
    hp_.window_seconds = file.get_float(key("input_audio_length"), hp_.window_seconds);
    hp_.n_vocab        = (int) file.get_int(key("vocab_size"), hp_.n_vocab);
    hp_.enc_embd       = (int) file.get_int(key("encoder.hidden_size"), hp_.enc_embd);
    hp_.enc_ff         = (int) file.get_int(key("encoder.intermediate_size"), hp_.enc_ff);
    hp_.enc_layers     = (int) file.get_int(key("encoder.layers"), hp_.enc_layers);
    hp_.enc_heads      = (int) file.get_int(key("encoder.heads"), hp_.enc_heads);
    hp_.n_mels         = (int) file.get_int(key("encoder.n_mels"), hp_.n_mels);
    hp_.n_fft          = (int) file.get_int(key("encoder.n_fft"), hp_.n_fft);
    hp_.win_length     = (int) file.get_int(key("encoder.win_length"), hp_.win_length);
    hp_.hop_length     = (int) file.get_int(key("encoder.hop_length"), hp_.hop_length);
    hp_.conv_kernel    = (int) file.get_int(key("encoder.conv_kernel"), hp_.conv_kernel);
    hp_.rope_base      = (float) file.get_float(key("encoder.rope_base"), hp_.rope_base);
    hp_.enc_eps        = (float) file.get_float(key("encoder.layer_norm_eps"), hp_.enc_eps);
    hp_.sub_eps        = (float) file.get_float(key("encoder.subsampling_layer_norm_eps"), hp_.sub_eps);
    hp_.enc_causal     = file.get_bool(key("encoder.causal"), hp_.enc_causal);
    std::vector<int64_t> ch = file.get_int_array(key("encoder.subsampling_channels"));
    std::vector<int64_t> dp = file.get_int_array(key("encoder.subsampling_depths"));
    if (ch.size() == 3 && dp.size() == 3) {
        hp_.sub_channels.assign(ch.begin(), ch.end());
        hp_.sub_depths.assign(dp.begin(), dp.end());
    }
    if (backbone_only_) {
        hp_.dec_layers = 0;
        return true;
    }
    std::vector<int64_t> durations = file.get_int_array(key("vocab.duration_templates"));
    vocab_.build(hp_.window_seconds, hp_.time_hz, file.get_string_array(key("vocab.prompts")),
                 file.get_string_array(key("vocab.structure_labels")), file.get_string_array(key("vocab.full_chord_labels")),
                 std::vector<int>(durations.begin(), durations.end()), file.get_string_array(key("vocab.detail_qualities")));
    if (vocab_.n_tokens != hp_.n_vocab) {
        if (err) *err = "sheetsage2 vocabulary size mismatch: built " + std::to_string(vocab_.n_tokens) + ", expected " + std::to_string(hp_.n_vocab);
        return false;
    }
    return true;
}

void Model::load_linear(const GgufFile & file, const std::string & name, LinearW & out, bool bias) {
    out.w = store_->add(file, name + ".weight");
    out.b = bias ? store_->add(file, name + ".bias", GGML_TYPE_F32) : nullptr;
}

void Model::load_norm(const GgufFile & file, const std::string & name, NormW & out) {
    out.w = store_->add(file, name + ".weight", GGML_TYPE_F32);
    out.b = store_->add(file, name + ".bias", GGML_TYPE_F32);
}

// PyTorch conv weight [C_out, C_in, 2] becomes a [2*C_in, C_out] matrix over frame pairs.
struct ggml_tensor * Model::load_resample(const GgufFile & file, const std::string & name, int c_in, int c_out) {
    std::vector<float> src = tensor_to_f32(file, name + ".weight");
    std::vector<float> dst((size_t) c_out * 2 * c_in);
    for (int o = 0; o < c_out; o++) {
        for (int i = 0; i < c_in; i++) {
            for (int k = 0; k < 2; k++) {
                dst[(size_t) o * 2 * c_in + (size_t) k * c_in + i] = src[((size_t) o * c_in + i) * 2 + k];
            }
        }
    }
    std::vector<uint8_t> f16((size_t) c_out * 2 * c_in * sizeof(ggml_fp16_t));
    ggml_fp32_to_fp16_row(dst.data(), (ggml_fp16_t *) f16.data(), (int64_t) dst.size());
    return store_->add_data(name + ".weight", GGML_TYPE_F16, { 2 * c_in, c_out }, std::move(f16));
}

bool Model::load(const std::string & path, const ModelOptions & options, std::string * err) {
    GgufFile file;
    if (!file.open(path, err) || !read_hparams(file, err)) {
        return false;
    }
    BackendOptions be;
    be.device    = options.device;
    be.n_threads = options.n_threads;
    if (!backend_init(be, err)) {
        return false;
    }
    mel_fb     = tensor_to_f32(file, "enc.mel.fb");
    mel_window = tensor_to_f32(file, "enc.mel.window");
    mel_mean   = tensor_to_f32(file, "enc.mel.mean");
    mel_std    = tensor_to_f32(file, "enc.mel.std");
    if (mel_fb.size() != (size_t) (hp_.n_fft / 2 + 1) * hp_.n_mels || mel_window.size() != (size_t) hp_.win_length) {
        if (err) *err = "sheetsage2 mel frontend tensors have unexpected shapes";
        return false;
    }

    const std::vector<std::string> head_names = file.get_string_array("sheetsage2.heads");
    size_t n_tensors = 8 + 12 * (size_t) (hp_.sub_depths[0] + hp_.sub_depths[1] + hp_.sub_depths[2]) + 40 * (size_t) hp_.enc_layers +
                       30 * (size_t) hp_.dec_layers + 5 * head_names.size() + extra_tensors_;
    store_ = std::make_unique<WeightStore>(n_tensors);

    sub.assign(3, SubBlock{});
    int c_in = hp_.n_mels;
    for (int b = 0; b < 3; b++) {
        std::string pfx   = "enc.sub." + std::to_string(b) + ".";
        int         c_out = hp_.sub_channels[(size_t) b];
        if (b > 0) {
            load_norm(file, pfx + "resample_norm", sub[(size_t) b].resample_norm);
            sub[(size_t) b].resample_w = load_resample(file, pfx + "resample", c_in, c_out);
            sub[(size_t) b].resample_b = store_->add(file, pfx + "resample.bias", GGML_TYPE_F32);
        }
        for (int l = 0; l < hp_.sub_depths[(size_t) b]; l++) {
            std::string   lp = pfx + "cnx." + std::to_string(l) + ".";
            ConvNextLayer cl;
            cl.dw_w = store_->add(file, lp + "dw.weight", GGML_TYPE_F32);
            cl.dw_b = store_->add(file, lp + "dw.bias", GGML_TYPE_F32);
            load_norm(file, lp + "norm", cl.norm);
            load_linear(file, lp + "fc1", cl.fc1);
            cl.grn_w = store_->add(file, lp + "grn.weight", GGML_TYPE_F32);
            cl.grn_b = store_->add(file, lp + "grn.bias", GGML_TYPE_F32);
            load_linear(file, lp + "fc2", cl.fc2);
            sub[(size_t) b].layers.push_back(cl);
        }
        c_in = c_out;
    }

    enc.assign((size_t) hp_.enc_layers, ConformerLayer{});
    for (int l = 0; l < hp_.enc_layers; l++) {
        std::string      p  = "enc.blk." + std::to_string(l) + ".";
        ConformerLayer & cl = enc[(size_t) l];
        load_norm(file, p + "ffn1_norm", cl.ffn1_norm);
        load_linear(file, p + "ffn1_up", cl.ffn1_up);
        load_linear(file, p + "ffn1_down", cl.ffn1_down);
        load_norm(file, p + "attn_norm", cl.attn_norm);
        load_linear(file, p + "attn_q", cl.wq);
        load_linear(file, p + "attn_k", cl.wk);
        load_linear(file, p + "attn_v", cl.wv);
        load_linear(file, p + "attn_output", cl.wo);
        load_norm(file, p + "conv_norm", cl.conv_norm);
        cl.conv_pw1 = store_->add(file, p + "conv_pw1.weight");
        cl.conv_dw  = store_->add(file, p + "conv_dw.weight", GGML_TYPE_F32);
        load_norm(file, p + "conv_dw_norm", cl.conv_dw_norm);
        cl.conv_pw2 = store_->add(file, p + "conv_pw2.weight");
        load_norm(file, p + "ffn2_norm", cl.ffn2_norm);
        load_linear(file, p + "ffn2_up", cl.ffn2_up);
        load_linear(file, p + "ffn2_down", cl.ffn2_down);
        load_norm(file, p + "final_norm", cl.final_norm);
    }
    if (backbone_only_) {
        return finish_load(file, err);
    }
    layer_weight = store_->add(file, "layer_weight", GGML_TYPE_F32);
    load_linear(file, "enc_proj", enc_proj);

    dec_token_embd = store_->add(file, "dec.token_embd.weight");
    dec_pos_embd   = store_->add(file, "dec.pos_embd.weight");
    load_norm(file, "dec.embd_norm", dec_embd_norm);
    dec.assign((size_t) hp_.dec_layers, DecoderLayer{});
    for (int l = 0; l < hp_.dec_layers; l++) {
        std::string    p  = "dec.blk." + std::to_string(l) + ".";
        DecoderLayer & dl = dec[(size_t) l];
        load_linear(file, p + "attn_q", dl.wq);
        load_linear(file, p + "attn_k", dl.wk);
        load_linear(file, p + "attn_v", dl.wv);
        load_linear(file, p + "attn_output", dl.wo);
        load_norm(file, p + "attn_norm", dl.attn_norm);
        load_linear(file, p + "cross_q", dl.cq);
        load_linear(file, p + "cross_k", dl.ck);
        load_linear(file, p + "cross_v", dl.cv);
        load_linear(file, p + "cross_output", dl.co);
        load_norm(file, p + "cross_norm", dl.cross_norm);
        load_linear(file, p + "ffn_up", dl.ffn_up);
        load_linear(file, p + "ffn_down", dl.ffn_down);
        load_norm(file, p + "ffn_norm", dl.ffn_norm);
    }
    load_refined(file, head_names);
    return finish_load(file, err);
}

void Model::load_refined(const GgufFile & file, const std::vector<std::string> & names) {
    if (names.empty()) return;
    const std::vector<int64_t> layers = file.get_int_array("sheetsage2.head_layers");
    auto index = [&](const std::string & name) { return (int) (std::find(names.begin(), names.end(), name) - names.begin()); };
    heads.assign(names.size(), FrameHead{});
    for (size_t h = 0; h < names.size(); h++) {
        FrameHead &       head = heads[h];
        const std::string base = "head." + names[h] + ".";
        head.load(file, names[h], h < layers.size() ? (int) layers[h] : 2);
        // each mix row becomes its softmax, the graph only scales and adds
        std::vector<float> mix = tensor_to_f32(file, base + "mix");
        head.mixes             = (int) mix.size() / (hp_.enc_layers + 1);
        softmax_rows(mix, hp_.enc_layers + 1);
        const int64_t n_mix = (int64_t) mix.size();
        head.mix            = store_->add_f32(base + "mix", { n_mix }, std::move(mix));
        head.norm_w = store_->add(file, base + "norm.weight", GGML_TYPE_F32);
        head.norm_b = store_->add(file, base + "norm.bias", GGML_TYPE_F32);
        head.inp_w  = store_->add(file, base + "inp.weight");
        head.inp_b  = store_->add(file, base + "inp.bias", GGML_TYPE_F32);
    }
    for (const std::string & name : file.get_string_array("sheetsage2.bar_heads")) bar_heads.push_back(index(name));
    std::vector<float> projection = tensor_to_f32(file, "bar_features.weight");
    bar_b                         = tensor_to_f32(file, "bar_features.bias");
    bar_w.assign(projection.size(), 0.0f);
    for (int o = 0; o < hp_.dec_embd; o++) {
        for (int i = 0; i < BAR_FEATURES; i++) bar_w[(size_t) i * hp_.dec_embd + o] = projection[(size_t) o * BAR_FEATURES + i];
    }
    for (const std::string & entry : file.get_string_array("sheetsage2.rescore")) {
        const size_t a = entry.find('|'), b = entry.find('|', a + 1);
        if (a == std::string::npos || b == std::string::npos) continue;
        RescoreTerm term;
        term.term   = entry.substr(0, a);
        term.weight = std::stof(entry.substr(a + 1, b - a - 1));
        for (size_t at = b + 1; at <= entry.size();) {
            const size_t plus = std::min(entry.find('+', at), entry.size());
            term.heads.push_back(index(entry.substr(at, plus - at)));
            at = plus + 1;
        }
        rescore.push_back(std::move(term));
    }
}

bool Model::finish_load(const GgufFile & file, std::string * err) {
    if (on_load_) {
        on_load_(file, *store_);
    }
    if (!store_->alloc(backend().main(), err)) {
        return false;
    }
    LOG_INFO("%s: %d conformer layers, %d decoder layers, %.0f MiB of weights", file.arch().c_str(), hp_.enc_layers, hp_.dec_layers,
             (double) store_->bytes() / (1 << 20));
    return true;
}

}  // namespace yue2::sheetsage
