#pragma once
// dit-flowedit.h: FlowEdit sampler (arXiv 2412.08629), inversion free text based editing of source latents

#include "dit-graph.h"
#include "dit-sampler.h"
#include "dit.h"
#include "philox.h"
#include "static-graph.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

// graph runs 2N slots: [0, N) target prompt, [N, 2N) source prompt, plus [2N, 3N) no prompt when guided
static int dit_ggml_flowedit(DiTGGML *       model,
                             const float *   x_src,
                             const float *   context_latents,
                             const float *   enc_tar,
                             const float *   enc_src,
                             int             enc_S,
                             int             T,
                             int             N,
                             int             num_steps,
                             const float *   schedule,
                             float *         output,
                             const int *     real_enc_S_tar,
                             const int *     real_enc_S_src,
                             const float *   context_switch,
                             int             cover_steps,
                             const float *   enc_tar_switch,
                             const float *   enc_src_switch,
                             const int *     real_enc_S_tar_switch,
                             const int *     real_enc_S_src_switch,
                             const int64_t * seeds,
                             float           n_min,
                             float           n_max,
                             int             n_avg,
                             float           strength,
                             float           renorm,
                             float           guidance_scale,
                             const int *     boost_lo,
                             const int *     boost_hi,
                             float           boost,
                             float           restart,
                             int             restart_repeats,
                             const char *    solver,
                             int             stork_substeps,
                             bool (*cancel)(void *),
                             void * cancel_data) {
    DiTGGMLConfig & c       = model->cfg;
    int             Oc      = c.out_channels;
    int             ctx_ch  = c.in_channels - Oc;
    int             in_ch   = c.in_channels;
    int             S       = T / c.patch_size;
    int             n_per   = T * Oc;
    int             n_total = N * n_per;
    bool            do_cfg  = guidance_scale > 1.0f && model->null_condition_emb;
    int             N_graph = do_cfg ? 3 * N : 2 * N;

    if (n_avg < 1) {
        n_avg = 1;
    }
    float i_min_f = (float) num_steps * n_min;
    int   i_max   = (int) ((float) num_steps * n_max);
    if (i_min_f < 0.0f) {
        i_min_f = 0.0f;
    }
    if (i_min_f > (float) (num_steps - 1)) {
        i_min_f = (float) (num_steps - 1);
    }
    int   i_min    = (int) i_min_f;
    float min_frac = i_min_f - (float) i_min;

    fprintf(stderr, "[DiT-FlowEdit] N=%d T=%d S=%d enc_S=%d steps=%d edit=[%.2f,%d) n_avg=%d strength=%.2f guidance=%.2f\n", N,
            T, S, enc_S, num_steps, i_min_f, i_max, n_avg, strength, do_cfg ? guidance_scale : 1.0f);

    size_t               ctx_size = ggml_tensor_overhead() * 8192 + ggml_graph_overhead_custom(8192, false);
    std::vector<uint8_t> ctx_buf(ctx_size);
    struct ggml_init_params gparams = {
        /*.mem_size   =*/ctx_size,
        /*.mem_buffer =*/ctx_buf.data(),
        /*.no_alloc   =*/true,
    };
    struct ggml_context * ctx = ggml_init(gparams);

    struct ggml_tensor * t_input  = NULL;
    struct ggml_tensor * t_output = NULL;
    struct ggml_cgraph * gf       = dit_ggml_build_graph(model, ctx, T, enc_S, N_graph, &t_input, &t_output);

    struct ggml_tensor * t_enc = ggml_graph_get_tensor(gf, "enc_hidden");
    int                  H_enc = (int) t_enc->ne[0];

    StaticGraph dit_graph;
    ggml_backend_sched_reset(model->sched);
    if (model->backend != model->cpu_backend) {
        const char * input_names[] = { "enc_hidden", "input_latents", "t", "t_r", "positions", "sa_mask_sw", "ca_mask" };
        for (const char * iname : input_names) {
            struct ggml_tensor * t = ggml_graph_get_tensor(gf, iname);
            if (t) {
                ggml_backend_sched_set_tensor_backend(model->sched, t, model->backend);
            }
        }
    }
    {
        const char * resident_names[] = { "enc_hidden", "positions", "sa_mask_sw", "ca_mask" };
        for (const char * rname : resident_names) {
            struct ggml_tensor * t = ggml_graph_get_tensor(gf, rname);
            if (t) {
                ggml_set_input(t);
                ggml_set_output(t);
            }
        }
    }
    if (!static_graph_alloc(&dit_graph, model->backend, model->sched, gf)) {
        fprintf(stderr, "[DiT-FlowEdit] FATAL: failed to allocate graph\n");
        ggml_free(ctx);
        return -1;
    }

    struct ggml_tensor * t_t  = ggml_graph_get_tensor(gf, "t");
    struct ggml_tensor * t_tr = ggml_graph_get_tensor(gf, "t_r");

    struct ggml_tensor * t_pos = ggml_graph_get_tensor(gf, "positions");
    std::vector<int32_t> pos_data(S * N_graph);
    for (int b = 0; b < N_graph; b++) {
        for (int i = 0; i < S; i++) {
            pos_data[b * S + i] = i;
        }
    }
    ggml_backend_tensor_set(t_pos, pos_data.data(), 0, S * N_graph * sizeof(int32_t));

    struct ggml_tensor *  t_sa_mask_sw = ggml_graph_get_tensor(gf, "sa_mask_sw");
    int                   win          = c.sliding_window;
    std::vector<uint16_t> sa_sw_data(S * S * N_graph);
    for (int b = 0; b < N_graph; b++) {
        for (int qi = 0; qi < S; qi++) {
            for (int ki = 0; ki < S; ki++) {
                int  dist                         = (qi > ki) ? (qi - ki) : (ki - qi);
                bool in_win                       = (win <= 0) || (S <= win) || (dist <= win);
                sa_sw_data[b * S * S + qi * S + ki] = ggml_fp32_to_fp16(in_win ? 0.0f : -INFINITY);
            }
        }
    }
    ggml_backend_tensor_set(t_sa_mask_sw, sa_sw_data.data(), 0, S * S * N_graph * sizeof(uint16_t));

    struct ggml_tensor *  t_ca_mask = ggml_graph_get_tensor(gf, "ca_mask");
    std::vector<uint16_t> ca_data(enc_S * S * N_graph);
    bool  boosted = boost_lo && boost_hi && boost > 0.0f && boost != 1.0f;
    float log_b   = boosted ? logf(boost) : 0.0f;
    auto  fill_ca = [&](const int * re_tar, const int * re_src, bool use_boost) {
        for (int g = 0; g < N_graph; g++) {
            int         b  = g % N;
            const int * rs = (g < N || g >= 2 * N) ? re_tar : re_src;
            int         re = rs ? rs[b] : enc_S;
            int         lo = (use_boost && g < N) ? boost_lo[b] : 0;
            int         hi = (use_boost && g < N) ? boost_hi[b] : 0;
            for (int qi = 0; qi < S; qi++) {
                for (int ki = 0; ki < enc_S; ki++) {
                    float v = ki < re ? (ki >= lo && ki < hi ? log_b : 0.0f) : -INFINITY;
                    ca_data[g * enc_S * S + qi * enc_S + ki] = ggml_fp32_to_fp16(v);
                }
            }
        }
    };
    fill_ca(real_enc_S_tar, real_enc_S_src, boosted);
    ggml_backend_tensor_set(t_ca_mask, ca_data.data(), 0, enc_S * S * N_graph * sizeof(uint16_t));

    std::vector<float> enc_buf((size_t) H_enc * enc_S * N_graph);
    size_t             enc_n = (size_t) H_enc * enc_S * N;
    memcpy(enc_buf.data(), enc_tar, enc_n * sizeof(float));
    memcpy(enc_buf.data() + enc_n, enc_src, enc_n * sizeof(float));
    std::vector<APGMomentumBuffer> apg_mbufs(do_cfg ? N : 0);
    if (do_cfg) {
        int                emb_n = (int) ggml_nelements(model->null_condition_emb);
        std::vector<float> null_emb(emb_n);
        if (model->null_condition_emb->type == GGML_TYPE_BF16) {
            std::vector<uint16_t> bf16_buf(emb_n);
            ggml_backend_tensor_get(model->null_condition_emb, bf16_buf.data(), 0, emb_n * sizeof(uint16_t));
            for (int i = 0; i < emb_n; i++) {
                uint32_t w = (uint32_t) bf16_buf[i] << 16;
                memcpy(&null_emb[i], &w, 4);
            }
        } else {
            ggml_backend_tensor_get(model->null_condition_emb, null_emb.data(), 0, emb_n * sizeof(float));
        }
        for (size_t s = 0; s < (size_t) enc_S * N; s++) {
            memcpy(enc_buf.data() + 2 * enc_n + s * H_enc, null_emb.data(), H_enc * sizeof(float));
        }
    }
    ggml_backend_tensor_set(t_enc, enc_buf.data(), 0, enc_buf.size() * sizeof(float));

    std::vector<float> input_buf((size_t) in_ch * T * N_graph);
    auto fill_ctx = [&](const float * cl) {
        for (int g = 0; g < N_graph; g++) {
            int b = g % N;
            for (int t = 0; t < T; t++) {
                memcpy(&input_buf[(size_t) g * T * in_ch + t * in_ch], &cl[(size_t) b * T * ctx_ch + t * ctx_ch],
                       ctx_ch * sizeof(float));
            }
        }
    };
    fill_ctx(context_latents);

    auto set_x = [&](int g, const float * x) {
        for (int t = 0; t < T; t++) {
            memcpy(&input_buf[(size_t) g * T * in_ch + t * in_ch + ctx_ch], &x[t * Oc], Oc * sizeof(float));
        }
    };

    std::vector<float> zt_edit(x_src, x_src + n_total);
    std::vector<float> zt_src(n_total), zt_tar(n_total), fwd_noise(n_per), v_delta(n_total);
    std::vector<float> v_out((size_t) n_per * N_graph), v_tar(n_per);
    int                tail_start = -1;

    // fresh forward noise per step and per avg sample, deterministic from the request seed
    auto make_noise = [&](int b, int step, int k) {
        int64_t sd = (seeds ? seeds[b] : 0) + 1000003LL * (int64_t) (step * n_avg + k + 1);
        philox_randn(sd & 0xFFFFFFFFLL, fwd_noise.data(), n_per, true);
    };

    auto run_graph = [&](float t_curr) {
        if (t_t) {
            ggml_backend_tensor_set(t_t, &t_curr, 0, sizeof(float));
        }
        if (t_tr) {
            ggml_backend_tensor_set(t_tr, &t_curr, 0, sizeof(float));
        }
        if (!dit_graph.direct) {
            ggml_backend_tensor_set(t_enc, enc_buf.data(), 0, enc_buf.size() * sizeof(float));
            ggml_backend_tensor_set(t_pos, pos_data.data(), 0, (size_t) S * N_graph * sizeof(int32_t));
            ggml_backend_tensor_set(t_sa_mask_sw, sa_sw_data.data(), 0, (size_t) S * S * N_graph * sizeof(uint16_t));
            ggml_backend_tensor_set(t_ca_mask, ca_data.data(), 0, (size_t) enc_S * S * N_graph * sizeof(uint16_t));
        }
        ggml_backend_tensor_set(t_input, input_buf.data(), 0, input_buf.size() * sizeof(float));
        static_graph_compute(&dit_graph, model->backend, model->sched, gf);
        ggml_backend_tensor_get(t_output, v_out.data(), 0, v_out.size() * sizeof(float));
    };

    bool switched = false;
    for (int step = 0; step < num_steps; step++) {
        if (cancel && cancel(cancel_data)) {
            fprintf(stderr, "[DiT] Cancelled at step %d/%d\n", step, num_steps);
            static_graph_release(&dit_graph, model->sched);
            ggml_free(ctx);
            return -1;
        }
        float t_curr = schedule[step];
        float t_prev = step + 1 < num_steps ? schedule[step + 1] : 0.0f;

        if (step < i_min) {
            fprintf(stderr, "[DiT] Step %d/%d t=%.3f (skipped)\n", step + 1, num_steps, t_curr);
            ace_progress("render", step + 1, num_steps);
            continue;
        }
        // fractional start so retention moves smoothly instead of in whole steps
        if (step == i_min && min_frac > 0.0f) {
            t_curr += min_frac * (t_prev - t_curr);
        }

        if (context_switch && cover_steps >= 0 && step >= cover_steps && !switched) {
            switched = true;
            fill_ctx(context_switch);
            if (enc_tar_switch) {
                memcpy(enc_buf.data(), enc_tar_switch, enc_n * sizeof(float));
            }
            if (enc_src_switch) {
                memcpy(enc_buf.data() + enc_n, enc_src_switch, enc_n * sizeof(float));
            }
            fill_ca(real_enc_S_tar_switch ? real_enc_S_tar_switch : real_enc_S_tar,
                    real_enc_S_src_switch ? real_enc_S_src_switch : real_enc_S_src, false);
            if (dit_graph.direct) {
                ggml_backend_tensor_set(t_enc, enc_buf.data(), 0, enc_buf.size() * sizeof(float));
                ggml_backend_tensor_set(t_ca_mask, ca_data.data(), 0,
                                        (size_t) enc_S * S * N_graph * sizeof(uint16_t));
            }
            fprintf(stderr, "[DiT-FlowEdit] switched to non-cover context at step %d/%d\n", step, num_steps);
        }

        if (step < i_max) {
            std::fill(v_delta.begin(), v_delta.end(), 0.0f);
            for (int k = 0; k < n_avg; k++) {
                for (int b = 0; b < N; b++) {
                    make_noise(b, step, k);
                    const float * xs = x_src + (size_t) b * n_per;
                    const float * ze = zt_edit.data() + (size_t) b * n_per;
                    float *       zs = zt_src.data() + (size_t) b * n_per;
                    float *       zt = zt_tar.data() + (size_t) b * n_per;
                    for (int i = 0; i < n_per; i++) {
                        zs[i] = (1.0f - t_curr) * xs[i] + t_curr * fwd_noise[i];
                        zt[i] = ze[i] + zs[i] - xs[i];
                    }
                    set_x(b, zt);
                    set_x(N + b, zs);
                    if (do_cfg) {
                        set_x(2 * N + b, zt);
                    }
                }
                run_graph(t_curr);
                float w = strength / (float) n_avg;
                for (int b = 0; b < N; b++) {
                    const float * vc = v_out.data() + (size_t) b * n_per;
                    const float * vs = v_out.data() + n_total + (size_t) b * n_per;
                    if (do_cfg) {
                        apg_forward(vc, v_out.data() + 2 * n_total + (size_t) b * n_per, guidance_scale, apg_mbufs[b],
                                    v_tar.data(), Oc, T);
                        vc = v_tar.data();
                    }
                    float * vd = v_delta.data() + (size_t) b * n_per;
                    for (int i = 0; i < n_per; i++) {
                        vd[i] += w * (vc[i] - vs[i]);
                    }
                }
            }
            for (int i = 0; i < n_total; i++) {
                zt_edit[i] += (t_prev - t_curr) * v_delta[i];
            }
        } else {
            tail_start = step;
            break;
        }
        fprintf(stderr, "[DiT] Step %d/%d t=%.3f\n", step + 1, num_steps, t_curr);
        ace_progress("render", step + 1, num_steps);
    }

    std::vector<float> xt_tar(tail_start >= 0 ? n_total : 0), eps_tail(xt_tar.size());
    float              t0 = tail_start >= 0 ? schedule[tail_start] : 0.0f;
    for (int b = 0; b < N && tail_start >= 0; b++) {
        make_noise(b, tail_start, 0);
        const float * xs = x_src + (size_t) b * n_per;
        const float * ze = zt_edit.data() + (size_t) b * n_per;
        float *       xt = xt_tar.data() + (size_t) b * n_per;
        memcpy(eps_tail.data() + (size_t) b * n_per, fwd_noise.data(), n_per * sizeof(float));
        for (int i = 0; i < n_per; i++) {
            xt[i] = ze[i] + t0 * fwd_noise[i] + (1.0f - t0) * xs[i] - xs[i];
        }
    }

    // restart the tail from more noise, 1 starts it from pure noise like plain cover does
    if (tail_start >= 0 && restart > 0.0f) {
        std::vector<float> v(n_total);
        auto velocity = [&](float t) {
            for (int b = 0; b < N; b++) {
                const float * xb = xt_tar.data() + (size_t) b * n_per;
                set_x(b, xb);
                set_x(N + b, xb);
                if (do_cfg) {
                    set_x(2 * N + b, xb);
                }
            }
            run_graph(t);
            for (int b = 0; b < N; b++) {
                const float * vc = v_out.data() + (size_t) b * n_per;
                if (do_cfg) {
                    apg_forward(vc, v_out.data() + 2 * n_total + (size_t) b * n_per, guidance_scale, apg_mbufs[b],
                                v_tar.data(), Oc, T);
                    vc = v_tar.data();
                }
                memcpy(v.data() + (size_t) b * n_per, vc, n_per * sizeof(float));
            }
        };
        float r    = restart > 1.0f ? 1.0f : restart;
        float t_hi = t0 + r * (1.0f - t0);
        float k    = (1.0f - t_hi) / (1.0f - t0);
        float var  = t_hi * t_hi - k * k * t0 * t0;
        float c_n  = var > 0.0f ? sqrtf(var) : 0.0f;
        std::vector<float> ts{ t_hi };
        for (int j = 0; j < tail_start; j++) {
            if (schedule[j] < t_hi - 1e-4f && schedule[j] > t0 + 1e-4f) {
                ts.push_back(schedule[j]);
            }
        }
        ts.push_back(t0);
        // going higher than ~0.81 rerolls the rhythm, so more blend repeats the same climb instead
        int reps = restart_repeats < 1 ? 1 : restart_repeats;
        for (int rep = 0; rep < reps; rep++) {
            for (int b = 0; b < N; b++) {
                make_noise(b, num_steps + 1 + rep, 0);
                float * xt = xt_tar.data() + (size_t) b * n_per;
                for (int i = 0; i < n_per; i++) {
                    xt[i] = k * xt[i] + c_n * fwd_noise[i];
                }
            }
            for (size_t s = 0; s + 1 < ts.size(); s++) {
                velocity(ts[s]);
                for (int i = 0; i < n_total; i++) {
                    xt_tar[i] -= (ts[s] - ts[s + 1]) * v[i];
                }
            }
        }
        fprintf(stderr, "[DiT-FlowEdit] cover blend %.2f: tail restarted %d times from t=%.3f down to %.3f in %d steps\n", r,
                reps, t_hi, t0, (int) ts.size() - 1);
    }

    static_graph_release(&dit_graph, model->sched);
    ggml_free(ctx);

    // the plain target half only needs one pass, so hand it to the stock sampler on an N sized graph
    if (tail_start >= 0) {
        fprintf(stderr, "[DiT-FlowEdit] plain target sampling from step %d/%d\n", tail_start, num_steps);
        int tail_cover = cover_steps < 0 ? -1 : (cover_steps > tail_start ? cover_steps - tail_start : 0);
        int rc         = dit_ggml_generate(model, xt_tar.data(), context_latents, enc_tar, enc_S, T, N,
                                           num_steps - tail_start, schedule + tail_start, output,
                                           do_cfg ? guidance_scale : 1.0f, nullptr,
                                           context_switch, tail_cover, cancel, cancel_data, real_enc_S_tar,
                                           enc_tar_switch, real_enc_S_tar_switch, seeds, true, 0.0f, 0.0f, "low",
                                           solver && solver[0] ? solver : "euler", stork_substeps, tail_start,
                                           num_steps, boost_lo, boost_hi, boost);
        if (rc != 0) {
            return rc;
        }
    } else {
        memcpy(output, zt_edit.data(), n_total * sizeof(float));
    }

    // edits average out detail, so match each channel's spread over time back to the source
    if (renorm > 0.0f) {
        for (int b = 0; b < N; b++) {
            float *       o  = output + (size_t) b * n_per;
            const float * xs = x_src + (size_t) b * n_per;
            float         gsum = 0.0f;
            for (int ch = 0; ch < Oc; ch++) {
                double mo = 0, ms = 0, vo = 0, vs = 0;
                for (int t = 0; t < T; t++) {
                    mo += o[t * Oc + ch];
                    ms += xs[t * Oc + ch];
                }
                mo /= T;
                ms /= T;
                for (int t = 0; t < T; t++) {
                    double d0 = o[t * Oc + ch] - mo, d1 = xs[t * Oc + ch] - ms;
                    vo += d0 * d0;
                    vs += d1 * d1;
                }
                float g = vo > 1e-12 ? (float) sqrt(vs / vo) : 1.0f;
                g       = g < 0.5f ? 0.5f : (g > 3.0f ? 3.0f : g);
                g       = 1.0f + renorm * (g - 1.0f);
                gsum += g;
                for (int t = 0; t < T; t++) {
                    o[t * Oc + ch] = (float) mo + g * (o[t * Oc + ch] - (float) mo);
                }
            }
            fprintf(stderr, "[DiT-FlowEdit] renorm %.2f, mean channel gain %.3f\n", renorm, gsum / Oc);
        }
    }
    return 0;
}
