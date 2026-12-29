#include "infer/retrieval.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

#include "../../hsvc/dsp.h"

namespace rvc {
namespace {

constexpr size_t kNearest = 8;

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

}

std::optional<VoiceIndex> load_index(const Gguf & f, int dim) {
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
    return idx;
}

void blend_with_index(const VoiceIndex & index, std::vector<float> & feats, int frames, float rate) {
    const int d = index.dim;
    if (rate <= 0 || feats.size() != static_cast<size_t>(frames) * d) return;
    const int64_t lists = static_cast<int64_t>(index.list_offsets.size()) - 1;
    hsvc::parallel_for(frames, [&](int from, int to) {
        std::vector<std::pair<float, int64_t>> near, best;
        std::vector<float> mix(d);
        for (int t = from; t < to; ++t) {
            float * q = &feats[static_cast<size_t>(t) * d];
            best.clear();
            const auto scan = [&](int64_t begin, int64_t end) {
                for (int64_t r = begin; r < end; ++r) best.emplace_back(distance(q, &index.vectors[static_cast<size_t>(r) * d], d), r);
            };
            if (lists <= 0) {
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
