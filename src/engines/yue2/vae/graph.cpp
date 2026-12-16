#include "vae/oobleck.h"

#include "common/log.h"

#include <algorithm>
#include <cmath>

namespace yue2 {

// Graph building for the Oobleck decoder and encoder. Activations are [T, C].
struct VaeGraphs {
    static struct ggml_tensor * snake(struct ggml_context * ctx, struct ggml_tensor * x, const Snake & s) {
        struct ggml_tensor * ax = ggml_mul(ctx, x, s.alpha_exp);
        struct ggml_tensor * sq = ggml_sqr(ctx, ggml_sin(ctx, ax));
        return ggml_add(ctx, x, ggml_mul(ctx, sq, s.beta_inv));
    }

    static struct ggml_tensor * conv(struct ggml_context * ctx, struct ggml_tensor * w, struct ggml_tensor * b, struct ggml_tensor * x,
                                     int stride, int pad, int dilation) {
        struct ggml_tensor * y = ggml_conv_1d(ctx, w, x, stride, pad, dilation);
        y                      = ggml_reshape_2d(ctx, y, y->ne[0], y->ne[1]);
        if (b) {
            y = ggml_add(ctx, y, ggml_reshape_2d(ctx, b, 1, b->ne[0]));
        }
        return y;
    }

    static struct ggml_tensor * conv_transposed(struct ggml_context * ctx, const DecoderBlock & blk, struct ggml_tensor * x) {
        struct ggml_tensor * xt  = ggml_cont(ctx, ggml_transpose(ctx, x));
        struct ggml_tensor * col = ggml_mul_mat(ctx, blk.up_w, xt);
        struct ggml_tensor * y   = ggml_col2im_1d(ctx, col, blk.stride, blk.out_ch, blk.pad);
        return ggml_add(ctx, y, ggml_reshape_2d(ctx, blk.up_b, 1, blk.up_b->ne[0]));
    }

    static struct ggml_tensor * res_unit(struct ggml_context * ctx, const ResUnit & r, struct ggml_tensor * x) {
        struct ggml_tensor * h = snake(ctx, x, r.snake1);
        h                      = conv(ctx, r.conv1_w, r.conv1_b, h, 1, 3 * r.dilation, r.dilation);
        h                      = snake(ctx, h, r.snake2);
        h                      = conv(ctx, r.conv2_w, r.conv2_b, h, 1, 0, 1);
        return ggml_add(ctx, x, h);
    }

    static struct ggml_tensor * decoder(struct ggml_context * ctx, const OobleckVae & vae, struct ggml_tensor * latent) {
        struct ggml_tensor * x = conv(ctx, vae.dec_in_w, vae.dec_in_b, latent, 1, 3, 1);
        for (const DecoderBlock & blk : vae.dec_blocks_) {
            x = conv_transposed(ctx, blk, snake(ctx, x, blk.snake));
            for (const ResUnit & r : blk.res) {
                x = res_unit(ctx, r, x);
            }
        }
        x = snake(ctx, x, vae.dec_out_snake_);
        return conv(ctx, vae.dec_out_w, nullptr, x, 1, 3, 1);
    }

    static struct ggml_tensor * encoder(struct ggml_context * ctx, const OobleckVae & vae, struct ggml_tensor * audio) {
        struct ggml_tensor * x = conv(ctx, vae.enc_in_w, vae.enc_in_b, audio, 1, 3, 1);
        for (const EncoderBlock & blk : vae.enc_blocks_) {
            for (const ResUnit & r : blk.res) {
                x = res_unit(ctx, r, x);
            }
            x = conv(ctx, blk.down_w, blk.down_b, snake(ctx, x, blk.snake), blk.stride, blk.pad, 1);
        }
        x = snake(ctx, x, vae.enc_out_snake_);
        return conv(ctx, vae.enc_out_w, vae.enc_out_b, x, 1, 1, 1);
    }
};

bool OobleckVae::decode(const std::vector<float> & latents, int core_frames, Audio & out, const std::function<bool()> & cancelled,
                        const std::function<void(int, int)> & progress, std::string * err) {
    const int     D      = hp_.latent_dim;
    const int64_t frames = (int64_t) latents.size() / D;
    if (frames < 1 || (int64_t) latents.size() != frames * D) {
        if (err) *err = "latents must be [frames, " + std::to_string(D) + "]";
        return false;
    }
    if (core_frames < 1) {
        core_frames = hp_.core_frames;
    }
    const int     halo  = hp_.halo_frames;
    const int64_t total = natural_output_length(frames);
    out.sample_rate     = hp_.sample_rate;
    out.channels        = hp_.audio_channels;
    out.samples.assign((size_t) total * hp_.audio_channels, 0.0f);
    const int tiles = (int) ((frames + core_frames - 1) / core_frames);

    std::vector<float> tile_in, tile_out;
    for (int tile = 0; tile < tiles; tile++) {
        if (cancelled && cancelled()) {
            if (err) *err = "cancelled";
            return false;
        }
        const int64_t start = (int64_t) tile * core_frames;
        const int64_t end   = std::min(frames, start + core_frames);
        const int64_t left  = std::max<int64_t>(0, start - halo);
        const int64_t right = std::min(frames, end + halo);
        const int64_t n     = right - left;
        // graph input is [T, D]: transpose the frame major latents
        tile_in.resize((size_t) n * D);
        for (int64_t t = 0; t < n; t++) {
            for (int d = 0; d < D; d++) {
                tile_in[(size_t) d * n + t] = latents[(size_t) (left + t) * D + d];
            }
        }
        struct ggml_context * ctx   = runner_->begin();
        struct ggml_cgraph *  gf    = runner_->new_graph();
        struct ggml_tensor *  input = graph_input(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, D), "latent");
        struct ggml_tensor *  audio = graph_output(VaeGraphs::decoder(ctx, *this, input), "audio");
        ggml_build_forward_expand(gf, audio);
        if (!runner_->alloc(gf)) {
            if (err) *err = "vae decode graph allocation failed, try a smaller --vae-chunk";
            return false;
        }
        tensor_set_f32(input, tile_in);
        if (!runner_->compute(gf)) {
            if (err) *err = "vae decode failed";
            return false;
        }
        tile_out = tensor_get_f32(audio);  // [T_audio, channels]
        const int64_t tile_len   = audio->ne[0];
        const int64_t out_start  = start * hp_.ratio;
        const int64_t out_end    = std::min(end * hp_.ratio, total);
        const int64_t crop_start = (start - left) * hp_.ratio;
        if (crop_start + (out_end - out_start) > tile_len) {
            if (err) *err = "vae tile did not cover its core";
            return false;
        }
        for (int64_t i = 0; i < out_end - out_start; i++) {
            for (int c = 0; c < hp_.audio_channels; c++) {
                out.samples[(size_t) (out_start + i) * hp_.audio_channels + c] = tile_out[(size_t) c * tile_len + crop_start + i];
            }
        }
        if (progress) {
            progress(tile + 1, tiles);
        }
    }
    runner_->reset();
    for (float v : out.samples) {
        if (!std::isfinite(v)) {
            if (err) *err = "vae produced non finite audio";
            return false;
        }
    }
    audio_clamp(out);
    return true;
}

bool OobleckVae::encode(const Audio & audio_in, std::vector<float> & latents, std::string * err) {
    if (!has_encoder()) {
        if (err) *err = "this vae gguf has no encoder";
        return false;
    }
    Audio audio = audio_to_stereo(audio_in.sample_rate == hp_.sample_rate ? audio_in : audio_resample(audio_in, hp_.sample_rate));
    const int64_t n = audio.frames();
    if (n < hp_.ratio) {
        if (err) *err = "audio shorter than one latent frame";
        return false;
    }
    // a whole song in one graph runs a 12gb card out of memory, so long audio goes in pieces with context
    const int64_t step = 500, context = 150, total = n / hp_.ratio;
    const bool    whole = total <= step + 2 * context;
    latents.clear();
    std::vector<float> planar;
    for (int64_t start = 0; start < std::max<int64_t>(total, 1); start += step) {
        const bool    last  = whole || start + step >= total;
        const int64_t left  = whole ? 0 : std::max<int64_t>(0, start - context);
        const int64_t from  = left * hp_.ratio;
        const int64_t to    = last ? n : std::min(n, (start + step + context) * hp_.ratio);
        const int64_t len   = to - from;
        planar.resize((size_t) len * hp_.audio_channels);
        for (int64_t t = 0; t < len; t++) {
            for (int c = 0; c < hp_.audio_channels; c++) {
                planar[(size_t) c * len + t] = audio.samples[(size_t) (from + t) * hp_.audio_channels + c];
            }
        }
        struct ggml_context * ctx    = runner_->begin();
        struct ggml_cgraph *  gf     = runner_->new_graph();
        struct ggml_tensor *  input  = graph_input(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, len, hp_.audio_channels), "audio");
        struct ggml_tensor *  latent = graph_output(VaeGraphs::encoder(ctx, *this, input), "latent");
        ggml_build_forward_expand(gf, latent);
        if (!runner_->alloc(gf)) {
            if (err) *err = "vae encode graph allocation failed";
            return false;
        }
        tensor_set_f32(input, planar);
        if (!runner_->compute(gf)) {
            if (err) *err = "vae encode failed";
            return false;
        }
        std::vector<float> raw    = tensor_get_f32(latent);  // [T, 128]: mean rows then scale rows
        const int64_t      frames = latent->ne[0];
        const int64_t      skip   = start - left;
        const int64_t      take   = last ? frames - skip : std::min(step, frames - skip);
        for (int64_t t = skip; t < skip + take; t++) {
            for (int d = 0; d < hp_.latent_dim; d++) {
                latents.push_back(raw[(size_t) d * frames + t]);
            }
        }
        runner_->reset();
        if (last) break;
    }
    return true;
}

}  // namespace yue2
