#pragma once
// dit-align.h: lyric cross-attention capture plus the lrc and lyric score math on top of it

#include "dit-graph.h"
#include "dit.h"
#include "static-graph.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

struct DitAlignHead {
    int layer;
    int head;
};

// lyric_alignment_layers_config from the reference, picked by model shape
static std::vector<DitAlignHead> dit_align_heads(const DiTGGMLConfig & c) {
    if (c.n_layers == 24 && c.n_heads == 16) {
        return {
            { 2, 6 }, { 3, 10 }, { 3, 11 }, { 4, 3 }, { 5, 8 }, { 5, 9 }, { 6, 8 }
        };
    }
    if (c.n_layers == 32 && c.n_heads == 32) {
        return {
            { 3, 18 }, { 3, 27 }, { 4, 22 }, { 5, 5 },  { 5, 6 },  { 5, 7 },
            { 6, 2 },  { 6, 12 }, { 6, 13 }, { 7, 20 }, { 7, 21 },
        };
    }
    return {};
}

// forward up to the deepest captured layer, N=1, outputs only the captured probs
static struct ggml_cgraph * dit_ggml_build_align_graph(DiTGGML *                         m,
                                                       struct ggml_context *             ctx,
                                                       int                               T,
                                                       int                               enc_S,
                                                       const std::vector<DitAlignHead> & heads,
                                                       int                               tok0,
                                                       int                               tok_n,
                                                       std::vector<DitCaCapture> &       caps) {
    DiTGGMLConfig &      c     = m->cfg;
    int                  S     = T / c.patch_size;
    int                  H_enc = (int) m->cond_emb_w->ne[0];
    struct ggml_cgraph * gf    = ggml_new_graph_custom(ctx, 8192, false);

    auto input = [](struct ggml_tensor * t, const char * name) {
        ggml_set_name(t, name);
        ggml_set_input(t);
        return t;
    };
    struct ggml_tensor * x          = input(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, c.in_channels, T, 1), "input_latents");
    struct ggml_tensor * enc_hidden = input(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, H_enc, enc_S, 1), "enc_hidden");
    struct ggml_tensor * t_val      = input(ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1), "t");
    struct ggml_tensor * tr_val     = input(ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1), "t_r");
    struct ggml_tensor * positions  = input(ggml_new_tensor_1d(ctx, GGML_TYPE_I32, S), "positions");
    struct ggml_tensor * sa_mask_sw = input(ggml_new_tensor_4d(ctx, GGML_TYPE_F16, S, S, 1, 1), "sa_mask_sw");
    struct ggml_tensor * ca_mask    = input(ggml_new_tensor_4d(ctx, GGML_TYPE_F16, enc_S, S, 1, 1), "ca_mask");

    struct ggml_tensor *tproj_t, *tproj_r;
    dit_ggml_build_temb(ctx, &m->time_embed, t_val, &tproj_t, "_t");
    dit_ggml_build_temb(ctx, &m->time_embed_r, ggml_sub(ctx, t_val, tr_val), &tproj_r, "_r");
    struct ggml_tensor * tproj = ggml_add(ctx, tproj_t, tproj_r);

    struct ggml_tensor * patched = ggml_reshape_3d(ctx, x, c.in_channels * c.patch_size, S, 1);
    struct ggml_tensor * hidden  = dit_ggml_linear_bias(ctx, m->proj_in_w, m->proj_in_b, patched);
    struct ggml_tensor * enc     = dit_ggml_linear_bias(ctx, m->cond_emb_w, m->cond_emb_b, enc_hidden);

    int last = 0;
    for (const DitAlignHead & h : heads) {
        last = (std::max)(last, h.layer);
    }
    caps.assign(last + 1, DitCaCapture());
    for (const DitAlignHead & h : heads) {
        DitCaCapture & cp = caps[h.layer];
        cp.heads[cp.n++]  = h.head;
        cp.tok0           = tok0;
        cp.tok_n          = tok_n;
    }
    for (int i = 0; i <= last; i++) {
        struct ggml_tensor * sa_mask = (m->layers[i].layer_type == 0) ? sa_mask_sw : nullptr;
        hidden = dit_ggml_build_layer(ctx, m, i, hidden, tproj, enc, positions, sa_mask, ca_mask, S, enc_S, 1,
                                      caps[i].n ? &caps[i] : nullptr);
    }
    for (DitCaCapture & cp : caps) {
        for (int i = 0; i < cp.n; i++) {
            ggml_build_forward_expand(gf, cp.out[i]);
        }
    }
    return gf;
}

// one conditioned forward at timestep t, probs[k] is frame major [S][tok_n] for heads[k]
static int dit_ggml_align_forward(DiTGGML *                         model,
                                  const float *                     xt,
                                  const float *                     context,
                                  const float *                     enc_data,
                                  int                               enc_S,
                                  int                               T,
                                  float                             t,
                                  const std::vector<DitAlignHead> & heads,
                                  int                               tok0,
                                  int                               tok_n,
                                  std::vector<std::vector<float>> & probs) {
    DiTGGMLConfig & c      = model->cfg;
    int             Oc     = c.out_channels;
    int             in_ch  = c.in_channels;
    int             ctx_ch = in_ch - Oc;
    int             S      = T / c.patch_size;
    int             H_enc  = (int) model->cond_emb_w->ne[0];

    size_t                  ctx_size = ggml_tensor_overhead() * 8192 + ggml_graph_overhead_custom(8192, false);
    std::vector<uint8_t>    ctx_buf(ctx_size);
    struct ggml_init_params gparams = { ctx_size, ctx_buf.data(), true };
    struct ggml_context *   ctx     = ggml_init(gparams);

    std::vector<DitCaCapture> caps;
    struct ggml_cgraph *      gf = dit_ggml_build_align_graph(model, ctx, T, enc_S, heads, tok0, tok_n, caps);

    const char * input_names[] = { "enc_hidden", "input_latents", "t", "t_r", "positions", "sa_mask_sw", "ca_mask" };
    ggml_backend_sched_reset(model->sched);
    if (model->backend != model->cpu_backend) {
        for (const char * name : input_names) {
            struct ggml_tensor * it = ggml_graph_get_tensor(gf, name);
            if (it) {
                ggml_backend_sched_set_tensor_backend(model->sched, it, model->backend);
            }
        }
    }
    StaticGraph sg;
    if (!static_graph_alloc(&sg, model->backend, model->sched, gf)) {
        fprintf(stderr, "[DiT-Align] FATAL: failed to allocate graph\n");
        ggml_free(ctx);
        return -1;
    }

    auto set = [&](const char * name, const void * data, size_t bytes) {
        struct ggml_tensor * it = ggml_graph_get_tensor(gf, name);
        if (it) {
            ggml_backend_tensor_set(it, data, 0, bytes);
        }
    };

    std::vector<float> input((size_t) in_ch * T);
    for (int i = 0; i < T; i++) {
        memcpy(&input[(size_t) i * in_ch], context + (size_t) i * ctx_ch, ctx_ch * sizeof(float));
        memcpy(&input[(size_t) i * in_ch + ctx_ch], xt + (size_t) i * Oc, Oc * sizeof(float));
    }
    set("input_latents", input.data(), input.size() * sizeof(float));
    set("enc_hidden", enc_data, (size_t) H_enc * enc_S * sizeof(float));
    set("t", &t, sizeof(float));
    set("t_r", &t, sizeof(float));

    std::vector<int32_t> pos(S);
    for (int i = 0; i < S; i++) {
        pos[i] = i;
    }
    set("positions", pos.data(), pos.size() * sizeof(int32_t));

    if (ggml_graph_get_tensor(gf, "sa_mask_sw")) {
        int                   win = c.sliding_window;
        std::vector<uint16_t> sw((size_t) S * S);
        uint16_t              zero = ggml_fp32_to_fp16(0.0f);
        uint16_t              ninf = ggml_fp32_to_fp16(-INFINITY);
        for (int qi = 0; qi < S; qi++) {
            for (int ki = 0; ki < S; ki++) {
                int dist                  = qi > ki ? qi - ki : ki - qi;
                sw[(size_t) qi * S + ki] = (win <= 0 || S <= win || dist <= win) ? zero : ninf;
            }
        }
        set("sa_mask_sw", sw.data(), sw.size() * sizeof(uint16_t));
    }
    std::vector<uint16_t> ca((size_t) enc_S * S, ggml_fp32_to_fp16(0.0f));
    set("ca_mask", ca.data(), ca.size() * sizeof(uint16_t));

    if (static_graph_compute(&sg, model->backend, model->sched, gf) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "[DiT-Align] FATAL: compute failed\n");
        static_graph_release(&sg, model->sched);
        ggml_free(ctx);
        return -1;
    }

    probs.clear();
    for (const DitAlignHead & h : heads) {
        const DitCaCapture & cp = caps[h.layer];
        int                  k  = 0;
        while (k < cp.n && cp.heads[k] != h.head) {
            k++;
        }
        std::vector<float> buf((size_t) tok_n * S);
        ggml_backend_tensor_get(cp.out[k], buf.data(), 0, buf.size() * sizeof(float));
        probs.push_back(std::move(buf));
    }

    static_graph_release(&sg, model->sched);
    ggml_free(ctx);
    return 0;
}

// torch.quantile(0.5) style median, linear between the two middle values
static double align_median(std::vector<double> & v) {
    size_t n = v.size();
    if (n == 0) {
        return 0.0;
    }
    size_t lo = (n - 1) / 2;
    std::nth_element(v.begin(), v.begin() + lo, v.end());
    double a = v[lo];
    if (n % 2 == 1) {
        return a;
    }
    double b = *std::min_element(v.begin() + lo + 1, v.end());
    return a + (b - a) * 0.5;
}

// dtw over cost x [R][F] row major, returns path as (row, col) pairs in time order
static std::vector<std::pair<int, int>> align_dtw(const std::vector<float> & x, int R, int F) {
    size_t              W = (size_t) F + 1;
    std::vector<float>  cost((size_t) (R + 1) * W, INFINITY);
    std::vector<int8_t> trace((size_t) (R + 1) * W, -1);
    cost[0] = 0.0f;
    for (int j = 1; j <= F; j++) {
        for (int i = 1; i <= R; i++) {
            float c0 = cost[(size_t) (i - 1) * W + j - 1];
            float c1 = cost[(size_t) (i - 1) * W + j];
            float c2 = cost[(size_t) i * W + j - 1];
            float cm;
            int8_t tr;
            if (c0 < c1 && c0 < c2) {
                cm = c0, tr = 0;
            } else if (c1 < c0 && c1 < c2) {
                cm = c1, tr = 1;
            } else {
                cm = c2, tr = 2;
            }
            cost[(size_t) i * W + j]  = x[(size_t) (i - 1) * F + j - 1] + cm;
            trace[(size_t) i * W + j] = tr;
        }
    }
    for (int j = 0; j <= F; j++) {
        trace[j] = 2;
    }
    for (int i = 0; i <= R; i++) {
        trace[(size_t) i * W] = 1;
    }
    std::vector<std::pair<int, int>> path;
    int                              i = R, j = F;
    while (i > 0 || j > 0) {
        path.push_back({ i - 1, j - 1 });
        int8_t tr = trace[(size_t) i * W + j];
        if (tr == 0) {
            i--, j--;
        } else if (tr == 1) {
            i--;
        } else if (tr == 2) {
            j--;
        } else {
            break;
        }
    }
    std::reverse(path.begin(), path.end());
    return path;
}

// token major copy of the frame major capture
static std::vector<double> align_token_major(const std::vector<float> & p, int R, int F) {
    std::vector<double> out((size_t) R * F);
    for (int f = 0; f < F; f++) {
        for (int r = 0; r < R; r++) {
            out[(size_t) r * F + f] = p[(size_t) f * R + r];
        }
    }
    return out;
}

// reference stamps aligner: bidirectional consensus, median suppression, zscore, head mean
static std::vector<float> align_consensus(const std::vector<std::vector<float>> & probs, int R, int F,
                                          double violence = 2.0) {
    int                              H = (int) probs.size();
    std::vector<std::vector<double>> proc(H);
    std::vector<double>              tmp;
    for (int h = 0; h < H; h++) {
        std::vector<double>   w = align_token_major(probs[h], R, F);
        std::vector<double> & p = proc[h];
        p.assign((size_t) R * F, 0.0);
        std::vector<double> col_max(F, -INFINITY), col_sum(F, 0.0);
        for (int r = 0; r < R; r++) {
            for (int f = 0; f < F; f++) {
                col_max[f] = (std::max)(col_max[f], w[(size_t) r * F + f]);
            }
        }
        for (int r = 0; r < R; r++) {
            for (int f = 0; f < F; f++) {
                col_sum[f] += exp(w[(size_t) r * F + f] - col_max[f]);
            }
        }
        for (int r = 0; r < R; r++) {
            const double * row = &w[(size_t) r * F];
            double         mx  = *std::max_element(row, row + F);
            double         sum = 0.0;
            for (int f = 0; f < F; f++) {
                sum += exp(row[f] - mx);
            }
            for (int f = 0; f < F; f++) {
                double rp              = exp(row[f] - mx) / sum;
                double cp              = exp(row[f] - col_max[f]) / col_sum[f];
                p[(size_t) r * F + f] = rp * cp;
            }
        }
        for (int r = 0; r < R; r++) {
            tmp.assign(p.begin() + (size_t) r * F, p.begin() + (size_t) (r + 1) * F);
            double med = align_median(tmp) * violence;
            for (int f = 0; f < F; f++) {
                double & v = p[(size_t) r * F + f];
                v          = (std::max)(0.0, v - med);
            }
        }
        for (int f = 0; f < F; f++) {
            tmp.resize(R);
            for (int r = 0; r < R; r++) {
                tmp[r] = p[(size_t) r * F + f];
            }
            double med = align_median(tmp) * violence;
            for (int r = 0; r < R; r++) {
                double & v = p[(size_t) r * F + f];
                v          = (std::max)(0.0, v - med);
                v          = v * v;
            }
        }
    }
    double sum = 0.0, sq = 0.0;
    size_t n   = (size_t) H * R * F;
    for (auto & p : proc) {
        for (double v : p) {
            sum += v;
        }
    }
    double mean = sum / (double) n;
    for (auto & p : proc) {
        for (double v : p) {
            sq += (v - mean) * (v - mean);
        }
    }
    double             sd = sqrt(sq / (double) n) + 1e-9;
    std::vector<float> calc((size_t) R * F);
    for (size_t i = 0; i < calc.size(); i++) {
        double acc = 0.0;
        for (auto & p : proc) {
            acc += (p[i] - mean) / sd;
        }
        calc[i] = (float) (acc / H);
    }
    return calc;
}

// reference lyric scorer: coverage^2 * monotonicity^2 * path confidence
static float align_lyric_score(const std::vector<std::vector<float>> & probs, int R, int F,
                               const std::vector<int> & type_mask) {
    int                 H = (int) probs.size();
    std::vector<double> e((size_t) R * F, 0.0);
    for (int h = 0; h < H; h++) {
        std::vector<double> w = align_token_major(probs[h], R, F);
        for (size_t i = 0; i < e.size(); i++) {
            e[i] += w[i] / H;
        }
    }
    double lo = *std::min_element(e.begin(), e.end());
    double hi = *std::max_element(e.begin(), e.end());
    for (double & v : e) {
        v = hi - lo > 1e-9 ? (v - lo) / (hi - lo) : 0.0;
    }
    std::vector<float> neg((size_t) R * F);
    for (size_t i = 0; i < e.size(); i++) {
        neg[i] = (float) -(e[i] * e[i]);
    }
    std::vector<std::pair<int, int>> path = align_dtw(neg, R, F);

    int    sung = 0, covered = 0;
    std::vector<double> cents;
    for (int r = 0; r < R; r++) {
        if (!type_mask[r]) {
            continue;
        }
        const double * row = &e[(size_t) r * F];
        sung++;
        if (*std::max_element(row, row + F) > 0.1) {
            covered++;
        }
        double sw = 0.0, st = 0.0;
        for (int f = 0; f < F; f++) {
            if (row[f] > 0.01) {
                sw += row[f];
                st += row[f] * f;
            }
        }
        if (sw > 1e-9) {
            cents.push_back(st / sw);
        }
    }
    double cov  = sung > 0 ? (double) covered / sung : 1.0;
    double mono = 1.0;
    if (cents.size() > 1) {
        int ok = 0;
        for (size_t i = 0; i + 1 < cents.size(); i++) {
            ok += cents[i + 1] >= cents[i] - 9.0;
        }
        mono = (double) ok / (double) (cents.size() - 1);
    }
    double conf = 0.0;
    if (!path.empty()) {
        for (auto & pc : path) {
            int r = pc.first < 0 ? R - 1 : pc.first;
            int f = pc.second < 0 ? F - 1 : pc.second;
            conf += e[(size_t) r * F + f];
        }
        conf /= (double) path.size();
    }
    double score = cov * cov * mono * mono * conf;
    score        = (std::min)(1.0, (std::max)(0.0, score));
    return (float) (round(score * 10000.0) / 10000.0);
}
