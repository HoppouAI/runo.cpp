#include "vae/oobleck.h"

#include "common/backend.h"
#include "common/log.h"

#include <cmath>

namespace yue2 {

bool OobleckVae::load_snake(const GgufFile & file, const std::string & prefix, Snake & snake) {
    std::vector<float> alpha = tensor_to_f32(file, prefix + ".alpha");
    std::vector<float> beta  = tensor_to_f32(file, prefix + ".beta");
    if (alpha.empty() || beta.empty()) {
        LOG_ERROR("missing snake parameters %s", prefix.c_str());
        return false;
    }
    for (float & a : alpha) {
        a = expf(a);
    }
    for (float & b : beta) {
        b = 1.0f / expf(b);
    }
    int64_t c       = (int64_t) alpha.size();
    snake.alpha_exp = store_->add_f32(prefix + ".alpha_exp", { 1, c }, std::move(alpha));
    snake.beta_inv  = store_->add_f32(prefix + ".beta_inv", { 1, c }, std::move(beta));
    return snake.alpha_exp && snake.beta_inv;
}

bool OobleckVae::load_conv(const GgufFile & file, const std::string & prefix, struct ggml_tensor *& w, struct ggml_tensor *& b, bool bias) {
    w = store_->add(file, prefix + ".weight", opt_.conv_type);
    b = bias ? store_->add(file, prefix + ".bias", GGML_TYPE_F32) : nullptr;
    return w && (!bias || b);
}

bool OobleckVae::load_conv_transposed(const GgufFile & file, const std::string & prefix, DecoderBlock & block) {
    const struct ggml_tensor * meta = file.tensor(prefix + ".weight");
    if (!meta) {
        LOG_ERROR("missing tensor %s.weight", prefix.c_str());
        return false;
    }
    // stored [K, OC, IC] (torch [IC, OC, K]); the GEMM wants A[ic, oc*K + k]
    const int          K = (int) meta->ne[0], OC = (int) meta->ne[1], IC = (int) meta->ne[2];
    std::vector<float> src = tensor_to_f32(file, prefix + ".weight");
    std::vector<float> perm((size_t) IC * K * OC);
    for (int ic = 0; ic < IC; ic++) {
        for (int oc = 0; oc < OC; oc++) {
            for (int k = 0; k < K; k++) {
                perm[(size_t) (oc * K + k) * IC + ic] = src[((size_t) ic * OC + oc) * K + k];
            }
        }
    }
    std::vector<uint8_t> bytes(ggml_row_size(opt_.conv_type, IC) * (size_t) K * OC);
    if (!convert_tensor_data(GGML_TYPE_F32, perm.data(), opt_.conv_type, bytes.data(), (int64_t) K * OC, IC)) {
        return false;
    }
    block.up_w   = store_->add_data(prefix + ".weight_gemm", opt_.conv_type, { IC, (int64_t) K * OC }, std::move(bytes));
    block.up_b   = store_->add(file, prefix + ".bias", GGML_TYPE_F32);
    block.in_ch  = IC;
    block.out_ch = OC;
    block.kernel = K;
    return block.up_w && block.up_b;
}

bool OobleckVae::load_res_unit(const GgufFile & file, const std::string & prefix, ResUnit & unit, int dilation) {
    unit.dilation = dilation;
    return load_snake(file, prefix + ".snake1", unit.snake1) && load_conv(file, prefix + ".conv1", unit.conv1_w, unit.conv1_b, true) &&
           load_snake(file, prefix + ".snake2", unit.snake2) && load_conv(file, prefix + ".conv2", unit.conv2_w, unit.conv2_b, true);
}

bool OobleckVae::load(const std::string & path, const VaeOptions & options, std::string * err) {
    GgufFile file;
    if (!file.open(path, err)) {
        return false;
    }
    if (file.arch() != "yue2_vae") {
        if (err) *err = path + " is not a yue2_vae GGUF";
        return false;
    }
    opt_               = options;
    hp_.sample_rate    = (int) file.get_int("yue2_vae.sample_rate", hp_.sample_rate);
    hp_.latent_dim     = (int) file.get_int("yue2_vae.latent_dim", hp_.latent_dim);
    hp_.enc_latent_dim = (int) file.get_int("yue2_vae.encoder_latent_dim", hp_.enc_latent_dim);
    hp_.channels       = (int) file.get_int("yue2_vae.channels", hp_.channels);
    hp_.audio_channels = (int) file.get_int("yue2_vae.audio_channels", hp_.audio_channels);
    hp_.ratio          = (int) file.get_int("yue2_vae.downsampling_ratio", hp_.ratio);
    hp_.core_frames    = (int) file.get_int("yue2_vae.decode_core_frames", hp_.core_frames);
    hp_.halo_frames    = (int) file.get_int("yue2_vae.decode_halo_frames", hp_.halo_frames);
    for (int64_t v : file.get_int_array("yue2_vae.c_mults")) hp_.c_mults.push_back((int) v);
    for (int64_t v : file.get_int_array("yue2_vae.strides")) hp_.strides.push_back((int) v);
    if (hp_.c_mults.empty() || hp_.c_mults.size() != hp_.strides.size()) {
        if (err) *err = "vae gguf is missing c_mults/strides metadata";
        return false;
    }
    BackendOptions be_opts;
    be_opts.device = options.device;
    if (!backend_init(be_opts, err)) {
        return false;
    }
    const size_t n_blocks = hp_.c_mults.size();
    store_                = std::make_unique<WeightStore>(n_blocks * 80 + 32);
    bool ok               = load_conv(file, "dec.in", dec_in_w, dec_in_b, true);
    dec_blocks_.resize(n_blocks);
    for (size_t i = 0; i < n_blocks && ok; i++) {
        DecoderBlock & b   = dec_blocks_[i];
        std::string    pfx = "dec.blk." + std::to_string(i);
        b.stride           = hp_.strides[n_blocks - 1 - i];
        b.pad              = (b.stride + 1) / 2;
        ok = load_snake(file, pfx + ".snake", b.snake) && load_conv_transposed(file, pfx + ".up", b);
        for (int r = 0; r < 3 && ok; r++) {
            ok = load_res_unit(file, pfx + ".res." + std::to_string(r), b.res[r], r == 0 ? 1 : (r == 1 ? 3 : 9));
        }
    }
    struct ggml_tensor * no_bias = nullptr;
    ok = ok && load_snake(file, "dec.out_snake", dec_out_snake_) && load_conv(file, "dec.out", dec_out_w, no_bias, false);
    if (ok && options.load_encoder && file.get_bool("yue2_vae.has_encoder", false)) {
        ok = load_conv(file, "enc.in", enc_in_w, enc_in_b, true);
        enc_blocks_.resize(n_blocks);
        for (size_t i = 0; i < n_blocks && ok; i++) {
            EncoderBlock & b   = enc_blocks_[i];
            std::string    pfx = "enc.blk." + std::to_string(i);
            b.stride           = hp_.strides[i];
            b.pad              = (b.stride + 1) / 2;
            for (int r = 0; r < 3 && ok; r++) {
                ok = load_res_unit(file, pfx + ".res." + std::to_string(r), b.res[r], r == 0 ? 1 : (r == 1 ? 3 : 9));
            }
            ok = ok && load_snake(file, pfx + ".snake", b.snake) && load_conv(file, pfx + ".down", b.down_w, b.down_b, true);
        }
        ok = ok && load_snake(file, "enc.out_snake", enc_out_snake_) && load_conv(file, "enc.out", enc_out_w, enc_out_b, true);
    }
    if (!ok) {
        if (err) *err = store_->last_error().empty() ? "vae tensors missing" : store_->last_error();
        return false;
    }
    if (!store_->alloc(backend().main(), err)) {
        return false;
    }
    runner_ = std::make_unique<GraphRunner>(4096);
    LOG_INFO("vae: %zu blocks, ratio %d, %s encoder, %.0f MiB", n_blocks, hp_.ratio, has_encoder() ? "with" : "no",
             (double) store_->bytes() / (1024.0 * 1024.0));
    return true;
}

int64_t OobleckVae::natural_output_length(int64_t frames) const {
    int64_t length = frames;
    for (const DecoderBlock & b : dec_blocks_) {
        length = (length - 1) * b.stride - 2 * b.pad + b.kernel;
    }
    return length;
}

void OobleckVae::release() {
    if (runner_) {
        runner_->release();
    }
}

int OobleckVae::core_frames_for(size_t free_bytes) const {
    // measured: a 1056 frame tile needs ~3.5 GiB of scratch, the last block's f32 activations dominate
    int    out_ch    = dec_blocks_.empty() ? hp_.channels : dec_blocks_.back().out_ch;
    size_t per_frame = (size_t) hp_.ratio * (size_t) out_ch * sizeof(float) * 7;
    size_t budget    = free_bytes > ((size_t) 1 << 30) ? free_bytes - ((size_t) 1 << 30) : 0;
    for (int tile : { 1024, 512, 256, 128, 64 }) {
        if ((size_t) (tile + 2 * hp_.halo_frames) * per_frame <= budget) {
            return tile;
        }
    }
    return 32;
}

}  // namespace yue2
