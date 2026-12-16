// pipeline-align.cpp: lrc timestamps and lyric scores from the dit cross attention

#include "bpe.h"
#include "dit-align.h"
#include "model-store.h"
#include "philox.h"
#include "pipeline-synth-impl.h"
#include "pipeline-synth-ops.h"
#include "sampling.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

static std::string align_trim(const std::string & s) {
    size_t a = s.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) {
        return "";
    }
    size_t b = s.find_last_not_of(" \t\r\n");
    return s.substr(a, b - a + 1);
}

static std::string align_stamp(float sec) {
    if (sec < 0.0f) {
        sec = 0.0f;
    }
    int  m = (int) (sec / 60.0f);
    char buf[32];
    snprintf(buf, sizeof(buf), "[%02d:%05.2f]", m, sec - m * 60.0f);
    return buf;
}

int ops_dit_align(const AceSynth * ctx, SynthState & s, const float * latents, int T_latent, AceAlignResult * out) {
    const AceRequest & r = s.rr;
    if (r.lyrics.empty() || align_trim(r.lyrics) == "[Instrumental]") {
        out->error = "no lyrics";
        return -1;
    }
    BPETokenizer * bpe = store_bpe(ctx->store, ctx->params.text_encoder_path);
    if (!bpe) {
        out->error = "tokenizer unavailable";
        return -1;
    }

    const char *     lang   = r.vocal_language.empty() ? "unknown" : r.vocal_language.c_str();
    std::string      header = std::string("# Languages\n") + lang + "\n\n# Lyric\n";
    std::vector<int> ids    = bpe_encode(bpe, header + r.lyrics + "<|endoftext|>", true);
    int              tok0   = (int) bpe_encode(bpe, header, false).size();
    int              tok1   = tok0;
    while (tok1 < (int) ids.size() && ids[tok1] != bpe->eos_id) {
        tok1++;
    }
    int R = tok1 - tok0;
    if (R <= 0 || tok1 > s.enc_S) {
        out->error = "lyric tokens out of range";
        return -1;
    }
    std::vector<int> lyric(ids.begin() + tok0, ids.begin() + tok1);

    DiTGGML * dit = store_require_dit(ctx->store, ctx->dit_key);
    if (!dit) {
        out->error = "dit unavailable";
        return -1;
    }
    ModelHandle dit_guard(ctx->store, dit);
    if (!ctx->params.use_fa) {
        dit->use_flash_attn = false;
    }
    std::vector<DitAlignHead> heads = dit_align_heads(dit->cfg);
    if (heads.empty()) {
        out->error = "no alignment heads for this model";
        return -1;
    }

    int                T  = s.T;
    int                Oc = s.Oc;
    int                F  = T / dit->cfg.patch_size;
    std::vector<float> noise((size_t) T * Oc);
    philox_randn(r.seed, noise.data(), (int) noise.size(), true);
    std::vector<float> pred((size_t) T * Oc, 0.0f);
    for (int t = 0; t < T; t++) {
        const float * src = t < T_latent ? latents + (size_t) t * Oc : ctx->meta->silence_full.data() + (size_t) t * Oc;
        memcpy(pred.data() + (size_t) t * Oc, src, Oc * sizeof(float));
    }
    float              t_last = 1.0f / (float) (s.num_steps > 0 ? s.num_steps : 8);
    std::vector<float> xt(pred.size());
    for (size_t i = 0; i < xt.size(); i++) {
        xt[i] = t_last * noise[i] + (1.0f - t_last) * pred[i];
    }

    s.timer.reset();
    std::vector<std::vector<float>> dit_probs, lm_probs;
    if (dit_ggml_align_forward(dit, xt.data(), s.context.data(), s.enc_hidden.data(), s.enc_S, T, t_last, heads, tok0,
                               R, dit_probs) != 0 ||
        dit_ggml_align_forward(dit, noise.data(), s.context.data(), s.enc_hidden.data(), s.enc_S, T, 1.0f, heads,
                               tok0, R, lm_probs) != 0) {
        out->error = "dit forward failed";
        return -1;
    }
    fprintf(stderr, "[DiT-Align] %d lyric tokens x %d frames, %d heads, %.1f ms\n", R, F, (int) heads.size(),
            s.timer.ms());

    std::vector<std::string> piece(R);
    std::vector<int>         type_mask(R, 1);
    bool                     in_bracket = false;
    for (int i = 0; i < R; i++) {
        piece[i] = bpe_decode(*bpe, { lyric[i] });
        if (piece[i].find('[') != std::string::npos) {
            in_bracket = true;
        }
        if (in_bracket) {
            type_mask[i] = 0;
        }
        if (piece[i].find(']') != std::string::npos) {
            in_bracket   = false;
            type_mask[i] = 0;
        }
    }
    out->dit_score = align_lyric_score(dit_probs, R, F, type_mask);
    out->lm_score  = align_lyric_score(lm_probs, R, F, type_mask);

    std::vector<float> calc = align_consensus(dit_probs, R, F);
    for (float & v : calc) {
        v = -v;
    }
    std::vector<std::pair<int, int>> path = align_dtw(calc, R, F);
    float                            spf  = (float) T_latent / 25.0f / (float) F;
    std::vector<float>               st(R, -1.0f), en(R, -1.0f);
    for (auto & pc : path) {
        if (pc.first < 0 || pc.first >= R) {
            continue;
        }
        float sec = pc.second * spf;
        if (st[pc.first] < 0.0f) {
            st[pc.first] = sec;
        }
        en[pc.first] = sec;
    }
    for (int i = 0; i < R; i++) {
        if (st[i] < 0.0f) {
            st[i] = en[i] = i > 0 ? en[i - 1] : 0.0f;
        }
        if (en[i] < st[i]) {
            en[i] = st[i];
        }
    }

    int first = 0;
    for (int i = 0; i < R; i++) {
        bool brk = piece[i].find('\n') != std::string::npos;
        if (!brk && i != R - 1) {
            continue;
        }
        std::vector<int> seg(lyric.begin() + first, lyric.begin() + i + 1);
        std::string      text = align_trim(bpe_decode(*bpe, seg));
        if (!text.empty()) {
            AceAlignLine line;
            line.text  = text;
            line.start = roundf(st[first] * 1000.0f) / 1000.0f;
            line.end   = roundf(en[i] * 1000.0f) / 1000.0f;
            out->lines.push_back(line);
            if (!out->lrc.empty()) {
                out->lrc += "\n";
            }
            out->lrc += align_stamp(line.start) + text;
        }
        first = i + 1;
    }
    fprintf(stderr, "[DiT-Align] %d lines, dit_score=%.4f lm_score=%.4f\n", (int) out->lines.size(), out->dit_score,
            out->lm_score);
    return 0;
}
