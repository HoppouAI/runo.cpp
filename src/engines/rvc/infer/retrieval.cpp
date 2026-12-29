#include "infer/retrieval.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <stdexcept>

#include "../../hsvc/dsp.h"

namespace rvc {
namespace {

constexpr size_t kNearest = 8;
constexpr int64_t kBlock = 16384, kPicked = 16;

template <typename T>
std::vector<T> read(const Gguf & f, const char * name, ggml_type type, int64_t count) {
    const ggml_tensor * t = f.tensor(name);
    if (!t || t->type != type || count <= 0 || ggml_nelements(t) != count) throw std::runtime_error(std::string("the index of this voice is broken: ") + name);
    const auto bytes = f.read(name);
    std::vector<T> out(static_cast<size_t>(count));
    std::memcpy(out.data(), bytes.data(), bytes.size());
    return out;
}

// lanes added side by side, a plain sum would not get vectorized
float distance(const float * a, const float * b, int d) {
    float lane[16] = {}, sum = 0;
    int i = 0;
    for (; i + 16 <= d; i += 16)
        for (int k = 0; k < 16; ++k) lane[k] += (a[i + k] - b[i + k]) * (a[i + k] - b[i + k]);
    for (; i < d; ++i) sum += (a[i] - b[i]) * (a[i] - b[i]);
    for (float v : lane) sum += v;
    return sum;
}

// the places of the highest scores, most stretches hold none of them and are skipped after one look at their peak
void top_rows(const float * score, int n, int each, int32_t * out) {
    std::pair<float, int32_t> best[kPicked];
    for (int i = 0; i < each; ++i) best[i] = {score[i], i};
    const auto worse = [](const auto & a, const auto & b) { return a.first > b.first; };
    std::make_heap(best, best + each, worse);
    for (int i = each; i < n; i += 64) {
        const int end = std::min(n, i + 64);
        float lane[8];
        std::fill(lane, lane + 8, score[i]);
        int k = i;
        for (; k + 8 <= end; k += 8)
            for (int j = 0; j < 8; ++j) lane[j] = score[k + j] > lane[j] ? score[k + j] : lane[j];
        float peak = *std::max_element(lane, lane + 8);
        for (; k < end; ++k) peak = std::max(peak, score[k]);
        if (peak <= best[0].first) continue;
        for (k = i; k < end; ++k) {
            if (score[k] <= best[0].first) continue;
            std::pop_heap(best, best + each, worse);
            best[each - 1] = {score[k], k};
            std::push_heap(best, best + each, worse);
        }
    }
    for (int i = 0; i < each; ++i) out[i] = best[i].second;
}

// a few more than needed from every block, rounding on the card can swap close ones and they are measured again after
std::vector<std::vector<int32_t>> pick_on(hsvc::Device & dev, const VoiceIndex & index, const std::vector<float> & feats, int frames) {
    std::vector<std::vector<int32_t>> out;
    std::vector<float> scores;
    for (const auto & [rows_on, half] : index.card->blocks) {
        const int64_t rows = rows_on->ne[1];
        hsvc::Graph g(dev);
        ggml_tensor * score = ggml_sub(g.ctx, ggml_mul_mat(g.ctx, rows_on, g.input(feats.data(), GGML_TYPE_F32, index.dim, frames)), half);
        g.run({score});
        hsvc::Graph::read(score, scores);
        const int each = static_cast<int>(std::min(kPicked, rows));
        auto & found = out.emplace_back(static_cast<size_t>(each) * frames);
        hsvc::parallel_for(frames, [&](int a, int b) {
            for (int t = a; t < b; ++t) top_rows(&scores[static_cast<size_t>(t) * rows], static_cast<int>(rows), each, &found[static_cast<size_t>(t) * each]);
        }, 16);
    }
    return out;
}

}

CardIndex::CardIndex(hsvc::Device & dev, const std::vector<float> & vectors, int dim) {
    const int64_t total = static_cast<int64_t>(vectors.size()) / dim, count = (total + kBlock - 1) / kBlock;
    ctx = ggml_init({static_cast<size_t>(count) * 2 * ggml_tensor_overhead(), nullptr, true});
    for (int64_t from = 0; from < total; from += kBlock) {
        const int64_t rows = std::min(kBlock, total - from);
        ggml_tensor * v = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, dim, rows);
        blocks.emplace_back(v, ggml_new_tensor_1d(ctx, GGML_TYPE_F32, rows));
    }
    buffer = ggml_backend_alloc_ctx_tensors(ctx, dev.gpu);
    if (!buffer) {
        blocks.clear();
        return;
    }
    ggml_backend_buffer_set_usage(buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    const std::vector<float> zero(static_cast<size_t>(dim), 0.0f);
    const float * at = vectors.data();
    for (auto & [v, half] : blocks) {
        std::vector<float> norm(static_cast<size_t>(v->ne[1]));
        for (size_t r = 0; r < norm.size(); ++r) norm[r] = distance(at + r * dim, zero.data(), dim) / 2;
        ggml_backend_tensor_set(v, at, 0, ggml_nbytes(v));
        ggml_backend_tensor_set(half, norm.data(), 0, ggml_nbytes(half));
        at += norm.size() * dim;
    }
}

CardIndex::~CardIndex() {
    if (buffer) ggml_backend_buffer_free(buffer);
    if (ctx) ggml_free(ctx);
}

std::optional<VoiceIndex> load_index(const Gguf & f, int dim, hsvc::Device & dev) {
    if (!f.has("rvc.index.dim") || f.num("rvc.index.dim") != dim || f.num("rvc.index.metric", 1) != 1) return std::nullopt;
    VoiceIndex idx;
    idx.dim = dim;
    idx.total = f.num("rvc.index.ntotal");
    const int64_t lists = f.num("rvc.index.nlist"), most = int64_t(1) << 26;
    if (idx.total <= 0 || idx.total > most || lists < 0 || lists > most) throw std::runtime_error("the index of this voice is broken");
    idx.nprobe = static_cast<int>(std::clamp<int64_t>(f.num("rvc.index.nprobe", 1), 1, std::max<int64_t>(1, lists)));
    if (lists > 0) {
        idx.centroids = read<float>(f, "index.centroids", GGML_TYPE_F32, lists * dim);
        idx.list_offsets = read<int64_t>(f, "index.list_offsets", GGML_TYPE_I64, lists + 1);
        const auto & at = idx.list_offsets;
        if (at.front() != 0 || at.back() != idx.total || !std::is_sorted(at.begin(), at.end())) throw std::runtime_error("the index of this voice is broken");
    }
    idx.vectors = read<float>(f, "index.vectors", GGML_TYPE_F32, idx.total * dim);
    if (lists <= 0) idx.card = std::make_unique<CardIndex>(dev, idx.vectors, dim);
    return idx;
}

void blend_with_index(hsvc::Device & dev, const VoiceIndex & index, std::vector<float> & feats, int frames, float rate) {
    const int d = index.dim;
    if (rate <= 0 || feats.size() != static_cast<size_t>(frames) * d) return;
    const int64_t lists = static_cast<int64_t>(index.list_offsets.size()) - 1;
    std::vector<std::vector<int32_t>> picked;
    if (index.card && !index.card->blocks.empty()) {
        try {
            picked = pick_on(dev, index, feats, frames);
        } catch (const std::exception & ex) {
            std::fprintf(stderr, "[rvc] searching the index without the card: %s\n", ex.what());
            picked.clear();
        }
    }
    hsvc::parallel_for(frames, [&](int from, int to) {
        std::vector<std::pair<float, int64_t>> near, best;
        std::vector<float> mix(d);
        for (int t = from; t < to; ++t) {
            float * q = &feats[static_cast<size_t>(t) * d];
            best.clear();
            const auto scan = [&](int64_t begin, int64_t end) {
                for (int64_t r = begin; r < end; ++r) best.emplace_back(distance(q, &index.vectors[static_cast<size_t>(r) * d], d), r);
            };
            if (!picked.empty()) {
                for (size_t b = 0; b < picked.size(); ++b) {
                    const int64_t first = static_cast<int64_t>(b) * kBlock;
                    const size_t each = picked[b].size() / static_cast<size_t>(frames);
                    for (size_t i = 0; i < each; ++i) {
                        const int64_t r = first + picked[b][static_cast<size_t>(t) * each + i];
                        best.emplace_back(distance(q, &index.vectors[static_cast<size_t>(r) * d], d), r);
                    }
                }
            } else if (lists <= 0) {
                scan(0, index.total);
            } else {
                near.clear();
                for (int64_t c = 0; c < lists; ++c) near.emplace_back(distance(q, &index.centroids[static_cast<size_t>(c) * d], d), c);
                std::partial_sort(near.begin(), near.begin() + index.nprobe, near.end());
                for (int p = 0; p < index.nprobe; ++p) scan(index.list_offsets[near[p].second], index.list_offsets[near[p].second + 1]);
            }
            const size_t k = std::min(kNearest, best.size());
            if (k == 0) continue;
            std::partial_sort(best.begin(), best.begin() + static_cast<int64_t>(k), best.end());
            double sum = 0, weight[kNearest];
            for (size_t i = 0; i < k; ++i) {
                const double s = std::max(static_cast<double>(best[i].first), 1e-12);
                sum += weight[i] = 1.0 / (s * s);
            }
            std::fill(mix.begin(), mix.end(), 0.0f);
            for (size_t i = 0; i < k; ++i) {
                const float * v = &index.vectors[static_cast<size_t>(best[i].second) * d];
                const float w = static_cast<float>(weight[i] / sum);
                for (int j = 0; j < d; ++j) mix[j] += v[j] * w;
            }
            for (int j = 0; j < d; ++j) q[j] = mix[j] * rate + q[j] * (1 - rate);
        }
    }, 16);
}

}
