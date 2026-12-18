#include "lyrics.h"

#include "memory.h"

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <vector>

using json = nlohmann::json;

namespace runo::lyrics {
namespace {

constexpr int    kRate = 16000, kWin = 400, kHop = 160, kFft = 512, kBins = 257, kMels = 80;
constexpr double kWindowS = 30.0, kContextS = 2.0;

struct Layer {
    ggml_tensor *ffn1_nw, *ffn1_nb, *ffn1_up, *ffn1_upb, *ffn1_down, *ffn1_downb;
    ggml_tensor *attn_nw, *attn_nb, *q, *qb, *k, *kb, *v, *vb, *o, *ob, *dist;
    ggml_tensor *conv_nw, *conv_nb, *conv_val, *conv_gate, *conv_dw, *conv_dwnw, *conv_dwnb, *conv_out;
    ggml_tensor *ffn2_nw, *ffn2_nb, *ffn2_up, *ffn2_upb, *ffn2_down, *ffn2_downb;
    ggml_tensor *fin_nw, *fin_nb;
};

struct Model {
    ggml_context *          weights = nullptr;
    ggml_backend_t          gpu = nullptr, cpu = nullptr;
    ggml_backend_buffer_t   buffer = nullptr;
    ggml_backend_sched_t    sched  = nullptr;
    int                     layers = 0, hidden = 0, heads = 0, kernel = 0, left = 0, right = 0, blank = 0, sep = 0;
    float                   eps = 1e-5f;
    std::vector<std::string> vocab;
    std::unordered_map<std::string, int> index;
    std::vector<float>      mel, window;
    std::vector<Layer>      layer;
    ggml_tensor *proj_nw = nullptr, *proj_nb = nullptr, *proj_w = nullptr, *proj_b = nullptr, *head_w = nullptr, *head_b = nullptr;
};

std::mutex  g_mu;
std::string g_path, g_device;
Model *     g_model = nullptr;

void unload(Model * m) {
    if (!m) return;
    if (m->sched) ggml_backend_sched_free(m->sched);
    if (m->buffer) ggml_backend_buffer_free(m->buffer);
    if (m->weights) ggml_free(m->weights);
    if (m->gpu && m->gpu != m->cpu) ggml_backend_free(m->gpu);
    if (m->cpu) ggml_backend_free(m->cpu);
    delete m;
}

ggml_backend_t cpu_backend() {
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (!cpu) return nullptr;
    ggml_backend_dev_t dev = ggml_backend_get_device(cpu);
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    if (reg) {
        auto set_threads = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
        if (set_threads) set_threads(cpu, std::max(1, (int) std::thread::hardware_concurrency() / 2));
    }
    return cpu;
}

Model * load(const std::string & path, const std::string & device) {
    ggml_context *   meta = nullptr;
    gguf_init_params params{ true, &meta };
    gguf_context *   gf = gguf_init_from_file(path.c_str(), params);
    if (!gf) throw std::runtime_error("cannot read " + path);
    Model * m = new Model();
    m->weights = meta;
    auto u32   = [&](const char * key) {
        const int64_t id = gguf_find_key(gf, key);
        if (id < 0) throw std::runtime_error(std::string("the lyrics model has no ") + key);
        return (int) gguf_get_val_u32(gf, id);
    };
    try {
        m->layers = u32("lyrics.layers");
        m->hidden = u32("lyrics.hidden");
        m->heads  = u32("lyrics.heads");
        m->kernel = u32("lyrics.kernel");
        m->left   = u32("lyrics.left_positions");
        m->right  = u32("lyrics.right_positions");
        m->blank  = u32("lyrics.blank");
        m->sep    = u32("lyrics.separator");
        m->eps    = gguf_get_val_f32(gf, gguf_find_key(gf, "lyrics.eps"));
        const int64_t vk = gguf_find_key(gf, "lyrics.vocab");
        for (size_t i = 0; i < gguf_get_arr_n(gf, vk); i++) {
            m->vocab.emplace_back(gguf_get_arr_str(gf, vk, i));
            m->index.emplace(m->vocab.back(), (int) i);
        }
        ggml_backend_dev_t dev = device.empty() || device == "CPU" ? nullptr : ggml_backend_dev_by_name(device.c_str());
        m->cpu                 = cpu_backend();
        m->gpu                 = dev ? ggml_backend_dev_init(dev, nullptr) : m->cpu;
        if (!m->cpu || !m->gpu) throw std::runtime_error("no backend for the lyrics model");
        size_t need = 0;
        for (ggml_tensor * t = ggml_get_first_tensor(meta); t; t = ggml_get_next_tensor(meta, t)) need += ggml_nbytes(t);
        if (m->gpu != m->cpu) runo::memory_make_room("lyrics", need + ((size_t) 768 << 20), device);
        m->buffer = ggml_backend_alloc_ctx_tensors(meta, m->gpu);
        if (!m->buffer) throw std::runtime_error("out of memory loading the lyrics model");
        std::ifstream file(path, std::ios::binary);
        const size_t  base = gguf_get_data_offset(gf);
        std::vector<char> bytes;
        for (int64_t i = 0; i < gguf_get_n_tensors(gf); i++) {
            const char *  name = gguf_get_tensor_name(gf, i);
            ggml_tensor * t    = ggml_get_tensor(meta, name);
            const size_t  n    = ggml_nbytes(t);
            bytes.resize(n);
            file.seekg((std::streamoff) (base + gguf_get_tensor_offset(gf, i)));
            file.read(bytes.data(), (std::streamsize) n);
            if (!file) throw std::runtime_error("the lyrics model file is cut short");
            ggml_backend_tensor_set(t, bytes.data(), 0, n);
            if (!strcmp(name, "fbank.mel")) m->mel.assign((const float *) bytes.data(), (const float *) bytes.data() + n / 4);
            if (!strcmp(name, "fbank.window")) m->window.assign((const float *) bytes.data(), (const float *) bytes.data() + n / 4);
        }
        gguf_free(gf);
        gf      = nullptr;
        auto get = [&](const std::string & name) {
            ggml_tensor * t = ggml_get_tensor(meta, name.c_str());
            if (!t) throw std::runtime_error("the lyrics model has no tensor " + name);
            return t;
        };
        m->proj_nw = get("proj.norm.weight");
        m->proj_nb = get("proj.norm.bias");
        m->proj_w  = get("proj.weight");
        m->proj_b  = get("proj.bias");
        m->head_w  = get("head.weight");
        m->head_b  = get("head.bias");
        for (int i = 0; i < m->layers; i++) {
            const std::string p = "layer." + std::to_string(i) + ".";
            Layer             l;
            l.ffn1_nw    = get(p + "ffn1.norm.weight");
            l.ffn1_nb    = get(p + "ffn1.norm.bias");
            l.ffn1_up    = get(p + "ffn1.up.weight");
            l.ffn1_upb   = get(p + "ffn1.up.bias");
            l.ffn1_down  = get(p + "ffn1.down.weight");
            l.ffn1_downb = get(p + "ffn1.down.bias");
            l.attn_nw    = get(p + "attn.norm.weight");
            l.attn_nb    = get(p + "attn.norm.bias");
            l.q          = get(p + "attn.q.weight");
            l.qb         = get(p + "attn.q.bias");
            l.k          = get(p + "attn.k.weight");
            l.kb         = get(p + "attn.k.bias");
            l.v          = get(p + "attn.v.weight");
            l.vb         = get(p + "attn.v.bias");
            l.o          = get(p + "attn.out.weight");
            l.ob         = get(p + "attn.out.bias");
            l.dist       = get(p + "attn.distance");
            l.conv_nw    = get(p + "conv.norm.weight");
            l.conv_nb    = get(p + "conv.norm.bias");
            l.conv_val   = get(p + "conv.value.weight");
            l.conv_gate  = get(p + "conv.gate.weight");
            l.conv_dw    = get(p + "conv.depthwise");
            l.conv_dwnw  = get(p + "conv.dw_norm.weight");
            l.conv_dwnb  = get(p + "conv.dw_norm.bias");
            l.conv_out   = get(p + "conv.out.weight");
            l.ffn2_nw    = get(p + "ffn2.norm.weight");
            l.ffn2_nb    = get(p + "ffn2.norm.bias");
            l.ffn2_up    = get(p + "ffn2.up.weight");
            l.ffn2_upb   = get(p + "ffn2.up.bias");
            l.ffn2_down  = get(p + "ffn2.down.weight");
            l.ffn2_downb = get(p + "ffn2.down.bias");
            l.fin_nw     = get(p + "final.norm.weight");
            l.fin_nb     = get(p + "final.norm.bias");
            m->layer.push_back(l);
        }
        if (m->mel.size() != (size_t) kMels * kBins || m->window.size() != (size_t) kWin) throw std::runtime_error("the lyrics model has a bad filterbank");
        ggml_backend_t             backends[2] = { m->gpu, m->cpu };
        ggml_backend_buffer_type_t bufts[2]    = { ggml_backend_get_default_buffer_type(m->gpu), ggml_backend_get_default_buffer_type(m->cpu) };
        m->sched = ggml_backend_sched_new(backends, bufts, m->gpu == m->cpu ? 1 : 2, 8192, false, true);
        if (!m->sched) throw std::runtime_error("no scheduler for the lyrics model");
        fprintf(stderr, "[lyrics] loaded %s on %s (%.0f MB)\n", path.c_str(), ggml_backend_name(m->gpu), (double) ggml_backend_buffer_get_size(m->buffer) / 1048576.0);
        return m;
    } catch (...) {
        if (gf) gguf_free(gf);
        unload(m);
        throw;
    }
}

void fft(std::vector<std::complex<double>> & a) {
    const size_t n = a.size();
    for (size_t i = 1, j = 0; i < n; i++) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(a[i], a[j]);
    }
    for (size_t len = 2; len <= n; len <<= 1) {
        const double               ang = -2.0 * 3.14159265358979323846 / (double) len;
        const std::complex<double> wl(std::cos(ang), std::sin(ang));
        for (size_t i = 0; i < n; i += len) {
            std::complex<double> w(1.0);
            for (size_t j = 0; j < len / 2; j++) {
                const std::complex<double> u = a[i + j], v = a[i + j + len / 2] * w;
                a[i + j]                     = u + v;
                a[i + j + len / 2]           = u - v;
                w *= wl;
            }
        }
    }
}

// kaldi style fbank as the seamless m4t extractor makes it, normalized per mel bin and stacked two frames deep
std::vector<float> features(const Model & m, const float * pcm, size_t n, int * out_frames) {
    *out_frames = 0;
    if (n < (size_t) kWin) return {};
    const int           frames = 1 + (int) ((n - kWin) / kHop);
    std::vector<double> mel((size_t) frames * kMels);
    std::vector<std::complex<double>> spec(kFft);
    double              buf[kWin];
    for (int f = 0; f < frames; f++) {
        const float * x    = pcm + (size_t) f * kHop;
        double        mean = 0;
        for (int i = 0; i < kWin; i++) mean += (buf[i] = (double) x[i] * 32768.0);
        mean /= kWin;
        for (int i = 0; i < kWin; i++) buf[i] -= mean;
        for (int i = kWin - 1; i > 0; i--) buf[i] -= 0.97 * buf[i - 1];
        buf[0] *= 1.0 - 0.97;
        for (int i = 0; i < kFft; i++) spec[i] = i < kWin ? buf[i] * (double) m.window[i] : 0.0;
        fft(spec);
        double power[kBins];
        for (int k = 0; k < kBins; k++) power[k] = std::norm(spec[k]);
        for (int b = 0; b < kMels; b++) {
            const float * row = m.mel.data() + (size_t) b * kBins;
            double        s   = 0;
            for (int k = 0; k < kBins; k++) s += row[k] * power[k];
            mel[(size_t) f * kMels + b] = std::log(std::max(s, 1.192092955078125e-07));
        }
    }
    for (int b = 0; b < kMels; b++) {
        double mean = 0, var = 0;
        for (int f = 0; f < frames; f++) mean += mel[(size_t) f * kMels + b];
        mean /= frames;
        for (int f = 0; f < frames; f++) var += std::pow(mel[(size_t) f * kMels + b] - mean, 2);
        var = frames > 1 ? var / (frames - 1) : 0.0;
        const double scale = 1.0 / std::sqrt(var + 1e-7);
        for (int f = 0; f < frames; f++) mel[(size_t) f * kMels + b] = (mel[(size_t) f * kMels + b] - mean) * scale;
    }
    // the extractor pads an odd frame count with its padding value of 1
    const int          stacked = (frames + 1) / 2;
    std::vector<float> out((size_t) stacked * kMels * 2, 1.0f);
    for (int f = 0; f < frames; f++) {
        for (int b = 0; b < kMels; b++) out[(size_t) (f / 2) * kMels * 2 + (size_t) (f % 2) * kMels + b] = (float) mel[(size_t) f * kMels + b];
    }
    *out_frames = stacked;
    return out;
}

// logits [frames, vocab] for one window
std::vector<float> forward(Model & m, const std::vector<float> & feats, int T) {
    const int  C = m.hidden, H = m.heads, D = C / H, V = (int) m.vocab.size();
    const size_t mem = ggml_tensor_overhead() * 8192 + ggml_graph_overhead_custom(8192, false);
    std::vector<uint8_t> arena(mem);
    ggml_init_params     ip{ mem, arena.data(), true };
    ggml_context *       ctx = ggml_init(ip);
    ggml_tensor *        x   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kMels * 2, T);
    ggml_set_input(x);
    ggml_tensor * rel_idx = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 2 * T - 1);
    ggml_set_input(rel_idx);
    auto norm = [&](ggml_tensor * t, ggml_tensor * w, ggml_tensor * b) { return ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, t, m.eps), w), b); };
    auto lin  = [&](ggml_tensor * t, ggml_tensor * w, ggml_tensor * b) {
        ggml_tensor * y = ggml_mul_mat(ctx, w, t);
        return b ? ggml_add(ctx, y, b) : y;
    };
    auto ffn = [&](ggml_tensor * t, ggml_tensor * up, ggml_tensor * upb, ggml_tensor * down, ggml_tensor * downb) { return lin(ggml_silu(ctx, lin(t, up, upb)), down, downb); };
    ggml_tensor * h = lin(norm(x, m.proj_nw, m.proj_nb), m.proj_w, m.proj_b);
    for (const Layer & l : m.layer) {
        h = ggml_add(ctx, h, ggml_scale(ctx, ffn(norm(h, l.ffn1_nw, l.ffn1_nb), l.ffn1_up, l.ffn1_upb, l.ffn1_down, l.ffn1_downb), 0.5f));
        ggml_tensor * a  = norm(h, l.attn_nw, l.attn_nb);
        ggml_tensor * q  = ggml_permute(ctx, ggml_reshape_3d(ctx, lin(a, l.q, l.qb), D, H, T), 0, 2, 1, 3);
        ggml_tensor * k  = ggml_permute(ctx, ggml_reshape_3d(ctx, lin(a, l.k, l.kb), D, H, T), 0, 2, 1, 3);
        ggml_tensor * vt = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_3d(ctx, lin(a, l.v, l.vb), D, H, T), 1, 2, 0, 3));
        ggml_tensor * kq = ggml_mul_mat(ctx, k, q);
        // relative key bias, q . e[clamp(j - i)] for every key j, read out of q . e over all 2T-1 offsets with a skewed view
        ggml_tensor * qe = ggml_mul_mat(ctx, ggml_get_rows(ctx, l.dist, rel_idx), q);
        const size_t  es  = ggml_element_size(qe);
        ggml_tensor * rel = ggml_view_3d(ctx, qe, T, T, H, (size_t) (2 * T - 2) * es, qe->nb[2], (size_t) (T - 1) * es);
        kq                = ggml_soft_max_ext(ctx, ggml_add(ctx, kq, rel), nullptr, 1.0f / std::sqrt((float) D), 0.0f);
        ggml_tensor * o   = ggml_mul_mat(ctx, vt, kq);
        o                 = ggml_reshape_2d(ctx, ggml_cont(ctx, ggml_permute(ctx, o, 0, 2, 1, 3)), C, T);
        h                 = ggml_add(ctx, h, lin(o, l.o, l.ob));
        ggml_tensor * c   = norm(h, l.conv_nw, l.conv_nb);
        c                 = ggml_mul(ctx, lin(c, l.conv_val, nullptr), ggml_sigmoid(ctx, lin(c, l.conv_gate, nullptr)));
        c                 = ggml_pad_ext(ctx, ggml_cont(ctx, ggml_transpose(ctx, c)), m.kernel - 1, 0, 0, 0, 0, 0, 0, 0);
        c                 = ggml_ssm_conv(ctx, ggml_reshape_3d(ctx, c, c->ne[0], c->ne[1], 1), l.conv_dw);
        c                 = ggml_reshape_2d(ctx, c, C, T);
        c                 = lin(ggml_silu(ctx, norm(c, l.conv_dwnw, l.conv_dwnb)), l.conv_out, nullptr);
        h                 = ggml_add(ctx, h, c);
        h                 = ggml_add(ctx, h, ggml_scale(ctx, ffn(norm(h, l.ffn2_nw, l.ffn2_nb), l.ffn2_up, l.ffn2_upb, l.ffn2_down, l.ffn2_downb), 0.5f));
        h                 = norm(h, l.fin_nw, l.fin_nb);
    }
    ggml_tensor * logits = lin(h, m.head_w, m.head_b);
    ggml_set_output(logits);
    ggml_cgraph * gr = ggml_new_graph_custom(ctx, 8192, false);
    ggml_build_forward_expand(gr, logits);
    ggml_backend_sched_reset(m.sched);
    if (!ggml_backend_sched_alloc_graph(m.sched, gr)) {
        ggml_free(ctx);
        throw std::runtime_error("out of memory running the lyrics model");
    }
    ggml_backend_tensor_set(x, feats.data(), 0, feats.size() * sizeof(float));
    std::vector<int32_t> idx(2 * T - 1);
    for (int r = 0; r < 2 * T - 1; r++) idx[r] = std::clamp(r - (T - 1), -m.left, m.right) + m.left;
    ggml_backend_tensor_set(rel_idx, idx.data(), 0, idx.size() * sizeof(int32_t));
    if (ggml_backend_sched_graph_compute(m.sched, gr) != GGML_STATUS_SUCCESS) {
        ggml_free(ctx);
        throw std::runtime_error("the lyrics model failed to run");
    }
    std::vector<float> out((size_t) T * V);
    ggml_backend_tensor_get(logits, out.data(), 0, out.size() * sizeof(float));
    ggml_backend_sched_reset(m.sched);
    ggml_free(ctx);
    return out;
}

struct Emissions {
    std::vector<float> logp;  // [frames, vocab], log softmax
    std::vector<float> time;  // seconds of each frame
    int                vocab = 0;
};

Emissions emissions(Model & m, const std::vector<float> & pcm) {
    Emissions    e;
    e.vocab        = (int) m.vocab.size();
    const double n = (double) pcm.size() / kRate, hop = kWindowS - 2 * kContextS;
    for (double start = 0; start < n; start += hop) {
        const double a = std::max(0.0, start - kContextS), b = std::min(n, a + kWindowS);
        const size_t s0 = (size_t) (a * kRate), s1 = std::min(pcm.size(), (size_t) (b * kRate));
        int          T  = 0;
        std::vector<float> feats = features(m, pcm.data() + s0, s1 - s0, &T);
        if (T < 2) continue;
        std::vector<float> logits = forward(m, feats, T);
        const double       fr     = T / (b - a);
        const int          keep0  = (int) std::lround((start - a) * fr);
        const int          keep1  = start + hop >= n ? T : (int) std::lround((start + hop - a) * fr);
        for (int f = std::max(0, keep0); f < std::min(T, keep1); f++) {
            const float * row = logits.data() + (size_t) f * e.vocab;
            float         mx  = *std::max_element(row, row + e.vocab);
            double        sum = 0;
            for (int v = 0; v < e.vocab; v++) sum += std::exp((double) row[v] - mx);
            const float lse = mx + (float) std::log(sum);
            for (int v = 0; v < e.vocab; v++) e.logp.push_back(row[v] - lse);
            e.time.push_back((float) (a + f / fr));
        }
    }
    return e;
}

std::vector<std::string> codepoints(const std::string & s) {
    std::vector<std::string> out;
    for (size_t i = 0; i < s.size();) {
        const unsigned char c   = (unsigned char) s[i];
        const size_t        len = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 1;
        out.push_back(s.substr(i, len));
        i += len;
    }
    return out;
}

struct LineHit {
    bool   found = false;
    double start = 0, end = 0, score = 0;
};

// ctc viterbi over blank, token, blank... for the whole song, one start and end per line
std::vector<LineHit> align(const Model & m, const Emissions & e, const std::vector<std::string> & lines) {
    std::vector<int> tok{ m.sep }, owner{ -1 };
    for (size_t li = 0; li < lines.size(); li++) {
        std::string word;
        auto        flush = [&] {
            bool any = false;
            for (const std::string & cp : codepoints(word)) {
                auto it = m.index.find(cp);
                if (it == m.index.end() || it->second == m.blank || it->second == m.sep) continue;
                tok.push_back(it->second);
                owner.push_back((int) li);
                any = true;
            }
            if (any) {
                tok.push_back(m.sep);
                owner.push_back(-1);
            }
            word.clear();
        };
        for (char ch : lines[li] + " ") {
            if (ch == ' ') flush();
            else word += ch;
        }
    }
    std::vector<LineHit> hits(lines.size());
    const int            T = (int) e.time.size(), L = (int) tok.size(), S = 2 * L + 1, V = e.vocab;
    if (T == 0 || L <= 1) return hits;
    const float        ninf = -std::numeric_limits<float>::infinity();
    std::vector<int>   ext(S);
    for (int s = 0; s < S; s++) ext[s] = s % 2 ? tok[s / 2] : m.blank;
    std::vector<float>   prev(S, ninf), cur(S, ninf);
    std::vector<uint8_t> back((size_t) T * S, 0);
    prev[0] = e.logp[m.blank];
    prev[1] = e.logp[ext[1]];
    for (int t = 1; t < T; t++) {
        const float * lp = e.logp.data() + (size_t) t * V;
        uint8_t *     bp = back.data() + (size_t) t * S;
        const int     hi = std::min(S, 2 * t + 2);
        for (int s = 0; s < hi; s++) {
            float   best = prev[s];
            uint8_t from = 0;
            if (s >= 1 && prev[s - 1] > best) {
                best = prev[s - 1];
                from = 1;
            }
            if (s >= 2 && ext[s] != m.blank && ext[s] != ext[s - 2] && prev[s - 2] > best) {
                best = prev[s - 2];
                from = 2;
            }
            cur[s] = best == ninf ? ninf : best + lp[ext[s]];
            bp[s]  = from;
        }
        for (int s = hi; s < S; s++) cur[s] = ninf;
        std::swap(prev, cur);
    }
    int s = prev[S - 1] >= prev[S - 2] ? S - 1 : S - 2;
    if (prev[s] == ninf) return hits;
    std::vector<int> first(L, -1), last(L, -1);
    std::vector<double> sum(lines.size(), 0.0);
    std::vector<int>    count(lines.size(), 0);
    for (int t = T - 1; t >= 0; t--) {
        if (s % 2) {
            const int k = s / 2;
            first[k]    = t;
            if (last[k] < 0) last[k] = t;
            if (owner[k] >= 0) {
                sum[owner[k]] += e.logp[(size_t) t * V + ext[s]];
                count[owner[k]]++;
            }
        }
        if (t > 0) s -= back[(size_t) t * S + s];
    }
    for (int k = 0; k < L; k++) {
        const int li = owner[k];
        if (li < 0 || first[k] < 0) continue;
        LineHit & h = hits[li];
        if (!h.found) {
            h.found = true;
            h.start = e.time[first[k]];
        }
        h.end = e.time[last[k]] + 0.02;
    }
    for (size_t li = 0; li < lines.size(); li++) {
        if (count[li]) hits[li].score = sum[li] / count[li];
    }
    return hits;
}

std::string greedy(const Model & m, const Emissions & e) {
    std::string out;
    int         prev = -1;
    for (size_t t = 0; t < e.time.size(); t++) {
        const float * lp = e.logp.data() + t * e.vocab;
        const int     id = (int) (std::max_element(lp, lp + e.vocab) - lp);
        if (id != prev && id != m.blank) out += id == m.sep ? " " : m.vocab[id];
        prev = id;
    }
    return out;
}

void reply(httplib::Response & res, int status, const json & body) {
    res.status = status;
    res.set_content(body.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
}

}  // namespace

void configure(const std::string & model_path, const std::string & device) {
    std::lock_guard<std::mutex> lock(g_mu);
    g_path   = model_path;
    g_device = device;
    runo::memory_register("lyrics", [] { return release(); });
}

size_t release() {
    std::unique_lock<std::mutex> lock(g_mu, std::try_to_lock);
    if (!lock.owns_lock() || !g_model) return 0;
    const size_t bytes = g_model->buffer ? ggml_backend_buffer_get_size(g_model->buffer) : 0;
    unload(g_model);
    g_model = nullptr;
    fprintf(stderr, "[lyrics] unloaded the lyrics model\n");
    return bytes;
}

void add_routes(httplib::Server & svr) {
    svr.Get("/lyrics/status", [](const httplib::Request &, httplib::Response & res) {
        std::lock_guard<std::mutex> lock(g_mu);
        reply(res, 200, { { "available", !g_path.empty() && std::ifstream(g_path).good() }, { "loaded", g_model != nullptr }, { "model", g_path } });
    });
    // {"path": "..."} points the aligner at a model file, a new path drops the loaded one
    svr.Post("/lyrics/model", [](const httplib::Request & req, httplib::Response & res) {
        json body = json::parse(req.body, nullptr, false);
        if (!body.is_object() || !body.contains("path") || !body["path"].is_string()) {
            reply(res, 400, { { "error", "send {\"path\": ...}" } });
            return;
        }
        const std::string path = body["path"].get<std::string>();
        std::lock_guard<std::mutex> lock(g_mu);
        if (path != g_path && g_model) {
            unload(g_model);
            g_model = nullptr;
        }
        g_path = path;
        reply(res, 200, { { "available", !g_path.empty() && std::ifstream(g_path).good() }, { "loaded", g_model != nullptr }, { "model", g_path } });
    });
    // multipart: audio is raw f32 mono 16 kHz pcm, request is {"lines": [normalized line text...], "text": bool}
    svr.Post("/lyrics/align", [](const httplib::Request & req, httplib::Response & res) {
        if (!req.form.has_file("audio") || !(req.form.has_file("request") || req.form.has_field("request"))) {
            reply(res, 400, { { "error", "send audio and request as multipart parts" } });
            return;
        }
        json body = json::parse(req.form.has_file("request") ? req.form.get_file("request").content : req.form.get_field("request"), nullptr, false);
        if (!body.is_object() || !body.contains("lines") || !body["lines"].is_array()) {
            reply(res, 400, { { "error", "request needs a lines array" } });
            return;
        }
        std::vector<std::string> lines;
        for (const auto & l : body["lines"]) lines.push_back(l.is_string() ? l.get<std::string>() : "");
        const std::string & raw = req.form.get_file("audio").content;
        std::vector<float>  pcm(raw.size() / sizeof(float));
        if (!pcm.empty()) memcpy(pcm.data(), raw.data(), pcm.size() * sizeof(float));
        std::lock_guard<std::mutex> lock(g_mu);
        try {
            if (g_path.empty()) throw std::runtime_error("no lyrics model is set, pass --lyrics-model or POST /lyrics/model");
            const auto t0 = std::chrono::steady_clock::now();
            if (!g_model) g_model = load(g_path, g_device);
            Emissions            e    = emissions(*g_model, pcm);
            std::vector<LineHit> hits = align(*g_model, e, lines);
            json                 out  = json::array();
            for (const LineHit & h : hits) out.push_back(h.found ? json{ { "start", h.start }, { "end", h.end }, { "score", h.score } } : json(nullptr));
            const double took = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            json         r    = { { "lines", out }, { "frames", e.time.size() }, { "seconds", (double) pcm.size() / kRate }, { "took", took } };
            if (body.value("text", false)) r["text"] = greedy(*g_model, e);
            fprintf(stderr, "[lyrics] aligned %zu lines on %.0f s of audio in %.2f s\n", lines.size(), (double) pcm.size() / kRate, took);
            reply(res, 200, r);
            if (!body.value("keep", false)) {
                unload(g_model);
                g_model = nullptr;
                fprintf(stderr, "[lyrics] helper job done, unloaded the lyrics model\n");
            }
        } catch (const std::exception & ex) {
            reply(res, 500, { { "error", ex.what() } });
        }
    });
}

}  // namespace runo::lyrics
