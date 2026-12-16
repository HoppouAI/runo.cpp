#include "audiotok/tokenizer.h"

#include "common/log.h"
#include "sheetsage/mel.h"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace yue2::audiotok {

namespace {

const double PI = 3.14159265358979323846;

const char * ARCH = "mert2";
const float  EPS  = 1e-5f;

std::string key(const char * suffix) {
    return std::string(ARCH) + "." + suffix;
}

struct ggml_tensor * norm(struct ggml_context * ctx, struct ggml_tensor * x, const sheetsage::NormW & w) {
    return ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, x, EPS), w.w), w.b);
}

struct ggml_tensor * linear(struct ggml_context * ctx, struct ggml_tensor * x, const sheetsage::LinearW & w) {
    return ggml_add(ctx, ggml_mul_mat(ctx, w.w, x), w.b);
}

// F.interpolate(mode="linear", align_corners=False) along time, frame major [n * channels]
std::vector<float> resize_frames(const std::vector<float> & x, int n_in, int n_out, int channels) {
    std::vector<float> out((size_t) n_out * channels);
    const float        scale = (float) n_in / (float) n_out;
    for (int i = 0; i < n_out; i++) {
        float src = std::max(0.0f, scale * ((float) i + 0.5f) - 0.5f);
        int   i0  = std::min((int) src, n_in - 1);
        int   i1  = i0 + (i0 < n_in - 1 ? 1 : 0);
        float l1  = src - (float) i0;
        float l0  = 1.0f - l1;
        const float * a = &x[(size_t) i0 * channels];
        const float * b = &x[(size_t) i1 * channels];
        float *       o = &out[(size_t) i * channels];
        for (int c = 0; c < channels; c++) {
            o[c] = l0 * a[c] + l1 * b[c];
        }
    }
    return out;
}

// per channel (x - mean) / (std + eps) over the whole song, population std like numpy
void instance_norm(std::vector<float> & x, int n, int channels) {
    std::vector<double> mean((size_t) channels, 0.0), var((size_t) channels, 0.0);
    for (int t = 0; t < n; t++) {
        for (int c = 0; c < channels; c++) {
            mean[(size_t) c] += x[(size_t) t * channels + c];
        }
    }
    for (double & m : mean) {
        m /= n;
    }
    for (int t = 0; t < n; t++) {
        for (int c = 0; c < channels; c++) {
            double d = x[(size_t) t * channels + c] - mean[(size_t) c];
            var[(size_t) c] += d * d;
        }
    }
    for (int c = 0; c < channels; c++) {
        double denom = std::sqrt(var[(size_t) c] / n) + EPS;
        for (int t = 0; t < n; t++) {
            float & v = x[(size_t) t * channels + c];
            v         = (float) ((v - mean[(size_t) c]) / denom);
        }
    }
}

// torchaudio.functional.resample defaults (hann windowed sinc, width 6, rolloff 0.99), the head was trained on its output
std::vector<float> torchaudio_resample(const std::vector<float> & x, int from, int to) {
    if (from == to || x.empty()) return x;
    const int    g     = std::gcd(from, to);
    const int    orig  = from / g, next = to / g;
    const double base  = std::min(orig, next) * 0.99;
    const int    width = (int) std::ceil(6.0 * orig / base);
    const int    taps  = 2 * width + orig;
    std::vector<float> kernel((size_t) next * taps);
    for (int p = 0; p < next; p++) {
        for (int k = 0; k < taps; k++) {
            double t = (-(double) p / next + (double) (k - width) / orig) * base;
            t        = std::clamp(t, -6.0, 6.0);
            double w = std::cos(t * PI / 12.0);
            t *= PI;
            kernel[(size_t) p * taps + k] = (float) ((t == 0.0 ? 1.0 : std::sin(t) / t) * w * w * base / orig);
        }
    }
    const int64_t      len = (int64_t) x.size();
    const int64_t      n   = (int64_t) std::ceil((double) next * len / orig);
    std::vector<float> out((size_t) n);
    for (int64_t j = 0; j < n; j++) {
        const int64_t start = (j / next) * orig - width;
        const float * kr    = &kernel[(size_t) (j % next) * taps];
        double        acc   = 0.0;
        for (int k = 0; k < taps; k++) {
            const int64_t i = start + k;
            if (i >= 0 && i < len) acc += (double) x[(size_t) i] * kr[k];
        }
        out[(size_t) j] = (float) acc;
    }
    return out;
}

// gated rms in dBFS over 40 ms frames, frames more than 40 dB under the loudest one are left out
double level_db(const std::vector<float> & x, int frame) {
    std::vector<double> rms;
    double              top = 0.0;
    for (size_t s = 0; s + (size_t) frame <= x.size(); s += (size_t) frame) {
        double acc = 0.0;
        for (int i = 0; i < frame; i++) {
            acc += (double) x[s + (size_t) i] * x[s + (size_t) i];
        }
        rms.push_back(std::sqrt(acc / frame));
        top = std::max(top, rms.back());
    }
    if (rms.empty() || top <= 0.0) return -INFINITY;
    const double gate = top * std::pow(10.0, -40.0 / 20.0);
    double       acc  = 0.0;
    int          kept = 0;
    for (double r : rms) {
        if (r > gate) {
            acc += r * r;
            kept++;
        }
    }
    return 20.0 * std::log10(std::sqrt(acc / kept));
}

// sliding min of the gain each sample needs over +-width, then a sliding mean of that, edges only count real samples
void limit_peaks(std::vector<float> & x, int width, float ceiling) {
    const size_t       n = x.size();
    std::vector<float> need(n), held(n);
    for (size_t i = 0; i < n; i++) {
        need[i] = std::min(1.0f, ceiling / std::max(std::fabs(x[i]), 1e-9f));
    }
    std::vector<size_t> dq(n);
    size_t              head = 0, tail = 0, next = 0;
    for (size_t i = 0; i < n; i++) {
        const size_t hi = std::min(n - 1, i + (size_t) width);
        for (; next <= hi; next++) {
            while (tail > head && need[dq[tail - 1]] >= need[next]) tail--;
            dq[tail++] = next;
        }
        while (dq[head] + (size_t) width < i) head++;
        held[i] = need[dq[head]];
    }
    std::vector<double> sum(n + 1, 0.0);
    for (size_t i = 0; i < n; i++) {
        sum[i + 1] = sum[i] + held[i];
    }
    for (size_t i = 0; i < n; i++) {
        const size_t lo = i >= (size_t) width ? i - (size_t) width : 0;
        const size_t hi = std::min(n, i + (size_t) width + 1);
        x[i] *= (float) ((sum[hi] - sum[lo]) / (double) (hi - lo));
    }
}

}  // namespace

Tokenizer::Tokenizer() : runner_(2048) {}

int Tokenizer::frame_hz() const {
    const sheetsage::Hparams & mh = model_.hparams();
    return mh.sample_rate / mh.frame_stride();
}

void Tokenizer::add_head(const GgufFile & file, WeightStore & store) {
    auto lin = [&](const std::string & name, sheetsage::LinearW & out) {
        out.w = store.add(file, name + ".weight");
        out.b = store.add(file, name + ".bias", GGML_TYPE_F32);
    };
    auto nrm = [&](const std::string & name, sheetsage::NormW & out) {
        out.w = store.add(file, name + ".weight", GGML_TYPE_F32);
        out.b = store.add(file, name + ".bias", GGML_TYPE_F32);
    };
    if (hp_.cvq) {
        nrm("tok.adapter.norm", adapter_norm_);
        gate_ = store.add(file, "tok.adapter.gate.weight");
        up_   = store.add(file, "tok.adapter.up.weight");
        down_ = store.add(file, "tok.adapter.down.weight");
        proj_.w   = store.add(file, "tok.proj.weight", GGML_TYPE_F32);
        proj_.b   = store.add(file, "tok.proj.bias", GGML_TYPE_F32);
        codebook_ = store.add(file, "tok.codebook", GGML_TYPE_F32);
        return;
    }
    lin("tok.inp", inp_);
    pos_ = store.add(file, "tok.pos", GGML_TYPE_F32);
    blocks_.assign((size_t) hp_.layers, Block{});
    for (int l = 0; l < hp_.layers; l++) {
        std::string p = "tok.blk." + std::to_string(l) + ".";
        Block &     b = blocks_[(size_t) l];
        nrm(p + "attn_norm", b.attn_norm);
        lin(p + "attn_q", b.wq);
        lin(p + "attn_k", b.wk);
        lin(p + "attn_v", b.wv);
        lin(p + "attn_output", b.wo);
        nrm(p + "ffn_norm", b.ffn_norm);
        lin(p + "ffn_up", b.up);
        lin(p + "ffn_down", b.down);
    }
    nrm("tok.norm", norm_);
    lin("tok.head", head_);
}

bool Tokenizer::load(const std::string & path, const sheetsage::ModelOptions & options, std::string * err) {
    {
        GgufFile file;
        if (!file.open(path, err)) return false;
        if (file.arch() != ARCH) {
            if (err) *err = path + " is not an audio tokenizer GGUF (arch " + file.arch() + ")";
            return false;
        }
        hp_.window        = (int) file.get_int(key("tok.window"), hp_.window);
        hp_.embd          = (int) file.get_int(key("tok.embd"), hp_.embd);
        hp_.layers        = (int) file.get_int(key("tok.layers"), hp_.layers);
        hp_.heads         = (int) file.get_int(key("tok.heads"), hp_.heads);
        hp_.ff            = (int) file.get_int(key("tok.ff"), hp_.ff);
        hp_.vocab         = (int) file.get_int(key("tok.vocab"), hp_.vocab);
        hp_.chunk_seconds = file.get_float(key("chunk_seconds"), hp_.chunk_seconds);
        hp_.cvq           = file.get_string(key("tok.kind")) == "cvq";
        hp_.cvq_dim       = (int) file.get_int(key("tok.dim"), hp_.cvq_dim);
        hp_.cvq_hidden    = (int) file.get_int(key("tok.hidden"), hp_.cvq_hidden);
        hp_.offset        = (int) file.get_int(key("tok.offset"), hp_.offset);
        hp_.instnorm      = file.get_bool(key("tok.instnorm"), hp_.instnorm);
        std::vector<float> band = file.get_float_array(key("tok.level_band"));
        if (band.size() == 2) {
            hp_.level_fit = true;
            hp_.level_lo  = band[0];
            hp_.level_hi  = band[1];
        }
    }
    model_.add_weights(hp_.cvq ? 8 : 7 + 16 * (size_t) hp_.layers, [this](const GgufFile & file, WeightStore & store) { add_head(file, store); });
    if (!model_.load(path, options, err)) return false;
    encoder_ = std::make_unique<sheetsage::Encoder>(model_);
    return true;
}

void Tokenizer::release() {
    if (encoder_) encoder_->release();
    runner_.release();
}

bool Tokenizer::features(const std::vector<float> & mono, const std::function<void(int, int)> & progress, const std::function<bool()> & cancelled,
                         std::vector<float> & feats, int * n_frames, std::string * err) {
    const sheetsage::Hparams & mh       = model_.hparams();
    const size_t               chunk    = hp_.chunk_seconds > 0 ? (size_t) std::lround(hp_.chunk_seconds * mh.sample_rate) : mono.size();
    const size_t               min_size = (size_t) mh.sample_rate;
    std::vector<size_t>        starts;
    for (size_t s = 0; s < mono.size(); s += chunk) {
        if (std::min(chunk, mono.size() - s) >= min_size) starts.push_back(s);
    }
    if (starts.empty()) {
        if (err) *err = "audio is shorter than a second";
        return false;
    }
    std::vector<float> hidden;
    int                n_hidden = 0;
    for (size_t i = 0; i < starts.size(); i++) {
        if (cancelled && cancelled()) {
            if (err) *err = "cancelled";
            return false;
        }
        std::vector<float> segment(mono.begin() + (std::ptrdiff_t) starts[i], mono.begin() + (std::ptrdiff_t) std::min(mono.size(), starts[i] + chunk));
        int                n_mel = 0, n_out = 0;
        std::vector<float> mel = sheetsage::mel_features(model_, segment, &n_mel);
        std::vector<float> out;
        if (!encoder_->hidden(mel, n_mel, out, &n_out, err)) return false;
        hidden.insert(hidden.end(), out.begin(), out.end());
        n_hidden += n_out;
        if (progress) progress((int) i + 1, (int) starts.size());
    }
    // python round() is half to even, so is nearbyint
    const int n = std::max(1, (int) std::nearbyint((double) mono.size() / mh.sample_rate * frame_hz()));
    feats       = resize_frames(hidden, n_hidden, n, mh.enc_embd);
    if (hp_.instnorm) instance_norm(feats, n, mh.enc_embd);
    if (hp_.cvq) {
        // the reference hands the head fp16 features
        for (float & v : feats) {
            v = ggml_fp16_to_fp32(ggml_fp32_to_fp16(v));
        }
    }
    *n_frames = n;
    return true;
}

bool Tokenizer::predict(const std::vector<float> & window, std::vector<int32_t> & pred, std::string * err) {
    const int C  = model_.hparams().enc_embd;
    const int D  = hp_.embd;
    const int H  = hp_.heads;
    const int HD = D / H;
    const int T  = hp_.window;

    struct ggml_context * ctx = runner_.begin();
    struct ggml_cgraph *  gf  = runner_.new_graph();
    struct ggml_tensor *  inp = graph_input(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, C, T), "feats");
    struct ggml_tensor *  x   = ggml_add(ctx, linear(ctx, inp, inp_), pos_);
    for (const Block & b : blocks_) {
        struct ggml_tensor * h = norm(ctx, x, b.attn_norm);
        struct ggml_tensor * q = ggml_permute(ctx, ggml_reshape_3d(ctx, linear(ctx, h, b.wq), HD, H, T), 0, 2, 1, 3);
        struct ggml_tensor * k = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_3d(ctx, linear(ctx, h, b.wk), HD, H, T), 0, 2, 1, 3));
        struct ggml_tensor * v = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_3d(ctx, linear(ctx, h, b.wv), HD, H, T), 0, 2, 1, 3));
        struct ggml_tensor * a = ggml_flash_attn_ext(ctx, q, k, v, nullptr, 1.0f / sqrtf((float) HD), 0.0f, 0.0f);
        ggml_flash_attn_ext_set_prec(a, GGML_PREC_F32);
        x = ggml_add(ctx, x, linear(ctx, ggml_reshape_2d(ctx, a, D, T), b.wo));
        h = norm(ctx, x, b.ffn_norm);
        x = ggml_add(ctx, x, linear(ctx, ggml_gelu_erf(ctx, linear(ctx, h, b.up)), b.down));
    }
    struct ggml_tensor * codes = graph_output(ggml_argmax(ctx, linear(ctx, norm(ctx, x, norm_), head_)), "codes");
    ggml_build_forward_expand(gf, codes);
    if (!runner_.alloc(gf)) {
        if (err) *err = "failed to allocate the audio tokenizer graph";
        return false;
    }
    tensor_set(inp, window.data(), window.size() * sizeof(float));
    if (!runner_.compute(gf)) {
        if (err) *err = "audio tokenizer compute failed";
        return false;
    }
    pred.resize((size_t) T);
    tensor_get(codes, pred.data(), pred.size() * sizeof(int32_t));
    return true;
}

// the cosine head sees one frame at a time, so frames go through in plain batches with no windows or seams
bool Tokenizer::predict_cvq(const std::vector<float> & feats, int n, std::vector<int32_t> & codes, std::string * err) {
    const int C     = model_.hparams().enc_embd;
    const int batch = 1024;
    codes.assign((size_t) n, 0);
    std::vector<int32_t> pred((size_t) batch);
    std::vector<float>   chunk((size_t) batch * C);
    for (int s0 = 0; s0 < n; s0 += batch) {
        const int len = std::min(batch, n - s0);
        std::fill(chunk.begin(), chunk.end(), 0.0f);
        std::copy(feats.begin() + (std::ptrdiff_t) s0 * C, feats.begin() + (std::ptrdiff_t) (s0 + len) * C, chunk.begin());

        struct ggml_context * ctx = runner_.begin();
        struct ggml_cgraph *  gf  = runner_.new_graph();
        struct ggml_tensor *  inp = graph_input(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, C, batch), "feats");
        struct ggml_tensor *  h   = norm(ctx, inp, adapter_norm_);
        struct ggml_tensor *  x   = ggml_add(ctx, inp, ggml_mul_mat(ctx, down_, ggml_mul(ctx, ggml_silu(ctx, ggml_mul_mat(ctx, gate_, h)), ggml_mul_mat(ctx, up_, h))));
        struct ggml_tensor *  p   = ggml_l2_norm(ctx, linear(ctx, x, proj_), 1e-12f);
        struct ggml_tensor *  out = graph_output(ggml_argmax(ctx, ggml_mul_mat(ctx, codebook_, p)), "codes");
        ggml_build_forward_expand(gf, out);
        if (!runner_.alloc(gf)) {
            if (err) *err = "failed to allocate the audio tokenizer graph";
            return false;
        }
        tensor_set(inp, chunk.data(), chunk.size() * sizeof(float));
        if (!runner_.compute(gf)) {
            if (err) *err = "audio tokenizer compute failed";
            return false;
        }
        tensor_get(out, pred.data(), pred.size() * sizeof(int32_t));
        std::copy(pred.begin(), pred.begin() + len, codes.begin() + s0);
    }
    return true;
}

bool Tokenizer::tokenize(const Audio & audio, const std::function<void(int, int)> & progress, const std::function<bool()> & cancelled,
                         std::vector<int32_t> & codes, std::string * err) {
    if (!encoder_) {
        if (err) *err = "audio tokenizer is not loaded";
        return false;
    }
    Audio mono;
    if (!hp_.cvq) {
        mono = audio_resample(audio_to_mono(audio), model_.hparams().sample_rate);
    } else {
        // reference path: each channel to 48 kHz, whole 40 ms frames, mean of the first two channels, then 24 kHz
        const int64_t                   frames = audio.frames();
        const int                       used   = std::min(audio.channels, 2);
        std::vector<std::vector<float>> ch((size_t) used);
        for (int c = 0; c < used; c++) {
            std::vector<float> x((size_t) frames);
            for (int64_t i = 0; i < frames; i++) {
                x[(size_t) i] = audio.samples[(size_t) (i * audio.channels + c)];
            }
            ch[(size_t) c] = torchaudio_resample(x, audio.sample_rate, 48000);
        }
        const size_t       n48 = ch[0].size() - ch[0].size() % 1920;
        std::vector<float> m48(n48);
        for (size_t i = 0; i < n48; i++) {
            m48[i] = used == 2 ? (ch[0][i] + ch[1][i]) / 2.0f : ch[0][i];
        }
        mono.channels    = 1;
        mono.sample_rate = model_.hparams().sample_rate;
        mono.samples     = torchaudio_resample(m48, 48000, mono.sample_rate);
    }
    if (hp_.cvq) {
        // one gain for the song if it sits outside the band the head was trained on
        const int frame = model_.hparams().frame_stride();
        mono.samples.resize(mono.samples.size() - mono.samples.size() % (size_t) frame);
        const double level = hp_.level_fit ? level_db(mono.samples, frame) : -INFINITY;
        if (std::isfinite(level)) {
            const double goal = std::min(std::max(level, (double) hp_.level_lo), (double) hp_.level_hi);
            const double gain = std::fabs(goal - level) < 0.5 ? 0.0 : goal - level;
            if (gain != 0.0) {
                const float g    = (float) std::pow(10.0, gain / 20.0);
                float       peak = 0.0f;
                for (float & v : mono.samples) {
                    v *= g;
                    peak = std::max(peak, std::fabs(v));
                }
                if (peak > 0.98f) limit_peaks(mono.samples, model_.hparams().sample_rate / 100, 0.98f);
                LOG_INFO("audio tokenizer: level %.1f dBFS, moved %+.1f dB", level, gain);
            }
        }
    }
    std::vector<float> feats;
    int                n = 0;
    auto encode_progress = [&](int done, int total) {
        if (progress) progress(done, total + 1);
    };
    if (!features(mono.samples, encode_progress, cancelled, feats, &n, err)) return false;

    if (hp_.cvq) {
        std::vector<int32_t> pred;
        if (!predict_cvq(feats, n, pred, err)) return false;
        codes.resize((size_t) n);
        for (int t = 0; t < n; t++) {
            codes[(size_t) t] = pred[(size_t) std::clamp(t - hp_.offset, 0, n - 1)];
        }
        if (progress) progress(1, 1);
        LOG_INFO("audio tokenizer: %.1f s of audio, %d codes", audio.seconds(), n);
        return true;
    }

    // same windows and seam trims as the reference tokenizer, later windows overwrite earlier ones
    const int        win  = hp_.window;
    const int        C    = model_.hparams().enc_embd;
    std::vector<int> starts;
    for (int s = 0; s < std::max(1, n - win + 1); s += win / 2) {
        starts.push_back(s);
    }
    if (starts.back() + win < n) starts.push_back(std::max(0, n - win));

    codes.assign((size_t) n, 0);
    std::vector<float>   window((size_t) win * C);
    std::vector<int32_t> pred;
    for (int s0 : starts) {
        if (cancelled && cancelled()) {
            if (err) *err = "cancelled";
            return false;
        }
        const int len = std::min(win, n - s0);
        std::fill(window.begin(), window.end(), 0.0f);
        std::copy(feats.begin() + (std::ptrdiff_t) s0 * C, feats.begin() + (std::ptrdiff_t) (s0 + len) * C, window.begin());
        if (!predict(window, pred, err)) return false;
        const int lo = s0 + (s0 == 0 ? 0 : win / 4);
        const int hi = s0 + len - (s0 + len >= n ? 0 : win / 4);
        for (int t = lo; t < hi; t++) {
            codes[(size_t) t] = pred[(size_t) (t - s0)];
        }
    }
    if (progress) progress(1, 1);
    LOG_INFO("audio tokenizer: %.1f s of audio, %d codes", audio.seconds(), n);
    return true;
}

}  // namespace yue2::audiotok
