#include "flash/blend.h"

#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml-cpu.h>
#include <ggml.h>
#include <gguf.h>
#include <llama.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <future>
#include <memory>
#include <stdexcept>
#include <thread>

const std::vector<std::pair<std::string, ggml_tensor *>> & llama_internal_get_tensor_map(const llama_model * model);

namespace flash {
namespace {

constexpr int Q8_BLOCK = 32;

struct Q8Block {
    ggml_fp16_t d;
    int8_t      q[Q8_BLOCK];
};
static_assert(sizeof(Q8Block) == 34, "q8_0 blocks are 34 bytes");

// grows but never clears, everything in it gets overwritten
template <typename T> struct Room {
    std::unique_ptr<T[]> v;
    size_t               size = 0;
    T *                  fit(size_t n) {
        if (n > size) v.reset(new T[n]), size = n;
        return v.get();
    }
};

bool supported(ggml_type type) {
    return type == GGML_TYPE_F32 || type == GGML_TYPE_F16 || type == GGML_TYPE_BF16 || type == GGML_TYPE_Q8_0;
}

template <typename Fn> void split_rows(int64_t rows, const Fn & fn) {
    const int64_t            n = std::clamp<int64_t>(std::thread::hardware_concurrency(), 1, 32), step = (rows + n - 1) / n;
    std::vector<std::thread> threads;
    for (int64_t from = step; from < rows; from += step) threads.emplace_back([&fn, from, step, rows] { fn(from, std::min(rows, from + step)); });
    fn(0, std::min(rows, step));
    for (std::thread & t : threads) t.join();
}

// a change smaller than one q8 step would round away every time, random rounding keeps it on average
void add_q8(Q8Block * blocks, const float * delta, int64_t count, uint32_t seed) {
    float    x[Q8_BLOCK], u[Q8_BLOCK];
    for (int64_t b = 0; b < count; b++) {
        Q8Block &   block = blocks[b];
        const float d     = ggml_fp16_to_fp32(block.d);
        float       most  = 0.0f;
        for (int i = 0; i < Q8_BLOCK; i++) {
            x[i] = d * block.q[i] + delta[b * Q8_BLOCK + i];
            most = std::max(most, std::fabs(x[i]));
        }
        block.d          = ggml_fp32_to_fp16(most / 127.0f);
        const float step = ggml_fp16_to_fp32(block.d), inverse = step > 0 ? 1.0f / step : 0.0f;
        for (int i = 0; i < Q8_BLOCK; i++) {
            uint32_t h = (seed * 40503u + (uint32_t) (b * Q8_BLOCK + i)) * 2654435761u;
            h          = (h ^ (h >> 15)) * 2246822519u;
            u[i]       = (float) (int32_t) ((h ^ (h >> 13)) >> 8) * (1.0f / 16777216.0f);
        }
        for (int i = 0; i < Q8_BLOCK; i++) block.q[i] = (int8_t) std::clamp(std::floor(x[i] * inverse + u[i]), -127.0f, 127.0f);
    }
}

void add_rows(ggml_type type, char * raw, const float * delta, int64_t width, int64_t from, int64_t to) {
    const size_t       stride = ggml_row_size(type, width);
    std::vector<float> row((size_t) width);
    for (int64_t r = from; r < to; r++) {
        char *        at  = raw + (size_t) r * stride;
        const float * add = delta + r * width;
        if (type == GGML_TYPE_Q8_0) {
            add_q8((Q8Block *) at, add, width / Q8_BLOCK, (uint32_t) r);
            continue;
        }
        if (type == GGML_TYPE_F16) ggml_cpu_fp16_to_fp32((const ggml_fp16_t *) at, row.data(), width);
        else if (type == GGML_TYPE_BF16) ggml_bf16_to_fp32_row((const ggml_bf16_t *) at, row.data(), width);
        else memcpy(row.data(), at, stride);
        for (int64_t i = 0; i < width; i++) row[(size_t) i] += add[i];
        if (type == GGML_TYPE_F16) ggml_cpu_fp32_to_fp16(row.data(), (ggml_fp16_t *) at, width);
        else if (type == GGML_TYPE_BF16) ggml_fp32_to_bf16_row(row.data(), (ggml_bf16_t *) at, width);
        else memcpy(at, row.data(), stride);
    }
}

// multiplies the lora halves on the card the weights live on
struct Multiplier {
    ggml_backend_t backend = nullptr;
    ggml_gallocr_t alloc   = nullptr;
    Room<float>    half;

    explicit Multiplier(ggml_backend_dev_t dev) {
        backend = ggml_backend_dev_init(dev, nullptr);
        if (!backend) throw std::runtime_error("could not open the graphics card to blend the lora");
        alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    }
    ~Multiplier() {
        if (alloc) ggml_gallocr_free(alloc);
        if (backend) ggml_backend_free(backend);
    }
    Multiplier(const Multiplier &)             = delete;
    Multiplier & operator=(const Multiplier &) = delete;

    void run(const Matrix & a, const Matrix & b, float scale, Room<float> & delta) {
        ggml_context * ctx = ggml_init({ ggml_tensor_overhead() * 8 + ggml_graph_overhead(), nullptr, true });
        ggml_tensor *  ta  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, a.rows, a.cols);
        ggml_tensor *  tb  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, b.cols, b.rows);
        ggml_set_input(ta);
        ggml_set_input(tb);
        ggml_tensor * out = ggml_scale(ctx, ggml_mul_mat(ctx, ta, tb), scale);
        ggml_set_output(out);
        ggml_cgraph * graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, out);
        bool ok = ggml_gallocr_alloc_graph(alloc, graph);
        if (ok) {
            float * turned = half.fit(a.v.size());
            for (int64_t c = 0; c < a.cols; c++)
                for (int64_t r = 0; r < a.rows; r++) turned[(size_t) (c * a.rows + r)] = a.v[(size_t) (r * a.cols + c)];
            ggml_backend_tensor_set(ta, turned, 0, ggml_nbytes(ta));
            ggml_backend_tensor_set(tb, b.v.data(), 0, ggml_nbytes(tb));
            ok = ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS;
        }
        if (ok) {
            ggml_backend_tensor_get(out, delta.fit((size_t) ggml_nelements(out)), 0, ggml_nbytes(out));
        }
        ggml_free(ctx);
        if (!ok) throw std::runtime_error("not enough graphics memory to blend the lora");
    }
};

// a few streams at once, one is slower than the card
struct Reader {
    std::array<std::ifstream, 4> in;

    explicit Reader(const std::string & path) {
        for (std::ifstream & s : in) s.open(path, std::ios::binary);
    }
    void read(size_t offset, size_t bytes, Room<char> & room) {
        char * const             raw  = room.fit(bytes);
        const size_t             part = bytes / in.size() + 1;
        std::vector<std::thread> threads;
        for (size_t i = 0; i < in.size() && i * part < bytes; i++) {
            threads.emplace_back([=] {
                in[i].seekg((std::streamoff) (offset + i * part));
                in[i].read(raw + i * part, (std::streamsize) std::min(part, bytes - i * part));
            });
        }
        for (std::thread & t : threads) t.join();
        for (const std::ifstream & s : in)
            if (!s) throw std::runtime_error("could not read the composer's weights back from its file");
    }
};

double seconds_since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

std::map<std::string, ggml_tensor *> tensors_of(const llama_model * model) {
    const auto & all = llama_internal_get_tensor_map(model);
    return { all.begin(), all.end() };
}

}  // namespace

bool Blend::open(const std::string & gguf, std::string * err) {
    if (file == gguf && !places.empty()) return true;
    gguf_context * g = gguf_init_from_file(gguf.c_str(), { true, nullptr });
    if (!g) {
        if (err) *err = "cannot read " + gguf;
        return false;
    }
    places.clear();
    for (int64_t i = 0; i < gguf_get_n_tensors(g); i++)
        places[gguf_get_tensor_name(g, i)] = { gguf_get_data_offset(g) + gguf_get_tensor_offset(g, i), gguf_get_tensor_size(g, i), (int) gguf_get_tensor_type(g, i) };
    gguf_free(g);
    file = gguf;
    return true;
}

bool Blend::apply(llama_model * model, const std::string & gguf, const std::vector<LoraWeight> & lora, float scale, std::string * err) {
    if (lora.empty() || !open(gguf, err)) return false;
    const auto started = std::chrono::steady_clock::now();
    try {
        const std::map<std::string, ggml_tensor *> tensors = tensors_of(model);
        std::set<std::string>                      wanted;
        // everything is checked before the first weight changes
        for (const LoraWeight & w : lora) {
            const auto t = tensors.find(w.name);
            const auto p = places.find(w.name);
            if (t == tensors.end() || p == places.end()) throw std::runtime_error("the composer has no " + w.name);
            const ggml_tensor * x = t->second;
            if (!x->buffer || (int) x->type != p->second.type || ggml_nbytes(x) != p->second.bytes) throw std::runtime_error(w.name + " is stored differently than in its file");
            if (!supported(x->type)) throw std::runtime_error(std::string(ggml_type_name(x->type)) + " weights are too coarse to blend into");
            if (w.a.cols != x->ne[0] || w.b.rows != x->ne[1] || w.a.rows != w.b.cols) throw std::runtime_error("the lora does not fit " + w.name);
            if (!wanted.insert(w.name).second) throw std::runtime_error("the lora has " + w.name + " twice");
        }
        Reader             in(gguf);
        Multiplier         multiply(ggml_backend_buft_get_device(ggml_backend_buffer_get_type(tensors.at(lora[0].name)->buffer)));
        Room<float>        delta;
        Room<char>         raw, ahead;
        const std::set<std::string> before = touched;
        for (const std::string & name : before) {
            if (wanted.count(name)) continue;
            const Place & p = places.at(name);
            in.read(p.offset, p.bytes, raw);
            ggml_backend_tensor_set(tensors.at(name), raw.v.get(), 0, p.bytes);
            touched.erase(name);
        }
        std::future<void> reading;
        auto              fetch = [&](size_t i) {
            const Place p = places.at(lora[i].name);
            reading       = std::async(std::launch::async, [&in, &ahead, p] { in.read(p.offset, p.bytes, ahead); });
        };
        fetch(0);
        for (size_t i = 0; i < lora.size(); i++) {
            const LoraWeight & w = lora[i];
            ggml_tensor *      x = tensors.at(w.name);
            multiply.run(w.a, w.b, scale, delta);
            reading.get();
            std::swap(raw, ahead);
            if (i + 1 < lora.size()) fetch(i + 1);
            split_rows(x->ne[1], [&](int64_t from, int64_t to) { add_rows(x->type, raw.v.get(), delta.v.get(), x->ne[0], from, to); });
            touched.insert(w.name);
            ggml_backend_tensor_set(x, raw.v.get(), 0, ggml_nbytes(x));
        }
    } catch (const std::exception & e) {
        if (err) *err = e.what();
        return false;
    }
    fprintf(stderr, "[LM] blended %zu lora weights into the composer in %.1f s\n", lora.size(), seconds_since(started));
    return true;
}

bool Blend::restore(llama_model * model, const std::string & gguf, std::string * err) {
    if (touched.empty()) return true;
    if (!open(gguf, err)) return false;
    const auto started = std::chrono::steady_clock::now();
    try {
        const std::map<std::string, ggml_tensor *> tensors = tensors_of(model);
        Reader                                     in(gguf);
        Room<char>                                 raw;
        for (const std::string & name : touched) {
            const Place & p = places.at(name);
            in.read(p.offset, p.bytes, raw);
            ggml_backend_tensor_set(tensors.at(name), raw.v.get(), 0, p.bytes);
        }
    } catch (const std::exception & e) {
        if (err) *err = e.what();
        return false;
    }
    fprintf(stderr, "[LM] put %zu composer weights back in %.1f s\n", touched.size(), seconds_since(started));
    touched.clear();
    return true;
}

}  // namespace flash
