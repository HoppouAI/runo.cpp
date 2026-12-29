// a gguf's tensors on one device plus the scheduler that runs graphs over them
#pragma once

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <fstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace hsvc {

struct Device {
    ggml_backend_t       gpu = nullptr, cpu = nullptr;
    ggml_backend_sched_t sched = nullptr;

    explicit Device(const std::string & name) {
        cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        if (!cpu) throw std::runtime_error("no cpu backend");
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(cpu));
        auto set_threads = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
        if (set_threads) set_threads(cpu, std::max(1, (int) std::thread::hardware_concurrency() / 2));
        ggml_backend_dev_t dev = name.empty() || name == "CPU" ? nullptr : ggml_backend_dev_by_name(name.c_str());
        gpu                    = dev ? ggml_backend_dev_init(dev, nullptr) : cpu;
        if (!gpu) {
            ggml_backend_free(cpu);
            throw std::runtime_error("cannot open " + name);
        }
        ggml_backend_t             backends[2] = { gpu, cpu };
        ggml_backend_buffer_type_t bufts[2]    = { ggml_backend_get_default_buffer_type(gpu), ggml_backend_get_default_buffer_type(cpu) };
        sched = ggml_backend_sched_new(backends, bufts, gpu == cpu ? 1 : 2, 4096, false, true);
    }

    ~Device() {
        if (sched) ggml_backend_sched_free(sched);
        if (gpu != cpu) ggml_backend_free(gpu);
        ggml_backend_free(cpu);
    }

    Device(const Device &)             = delete;
    Device & operator=(const Device &) = delete;
};

struct Weights {
    ggml_context *        ctx    = nullptr;
    gguf_context *        gf     = nullptr;
    ggml_backend_buffer_t buffer = nullptr;
    std::string           path;

    Weights(const std::string & file, const char * arch, Device * dev) : path(file) {
        gguf_init_params params{ true, &ctx };
        gf = gguf_init_from_file(file.c_str(), params);
        if (!gf) throw std::runtime_error("cannot read " + file);
        try {
            const int64_t id = gguf_find_key(gf, "general.architecture");
            if (id < 0 || std::string(gguf_get_val_str(gf, id)) != arch) throw std::runtime_error(file + " is not a " + arch + " file");
            // without a device only the header is read
            if (dev) fill(dev);
        } catch (...) {
            close();
            throw;
        }
    }

    ~Weights() { close(); }

    Weights(const Weights &)             = delete;
    Weights & operator=(const Weights &) = delete;

    size_t bytes() const { return buffer ? ggml_backend_buffer_get_size(buffer) : 0; }

    bool has(const std::string & name) const { return ggml_get_tensor(ctx, name.c_str()) != nullptr; }

    ggml_tensor * get(const std::string & name) const {
        ggml_tensor * t = ggml_get_tensor(ctx, name.c_str());
        if (!t) throw std::runtime_error(path + " has no tensor " + name);
        return t;
    }

    std::vector<float> floats(const std::string & name) const {
        ggml_tensor * t = get(name);
        if (t->type != GGML_TYPE_F32) throw std::runtime_error(name + " has to be f32");
        std::vector<float> out(ggml_nelements(t));
        ggml_backend_tensor_get(t, out.data(), 0, ggml_nbytes(t));
        return out;
    }

    int u32(const char * key) const {
        const int64_t id = gguf_find_key(gf, key);
        if (id < 0 || gguf_get_kv_type(gf, id) != GGUF_TYPE_UINT32) throw std::runtime_error(path + " has no " + key);
        return (int) gguf_get_val_u32(gf, id);
    }

    float f32(const char * key) const {
        const int64_t id = gguf_find_key(gf, key);
        if (id < 0 || gguf_get_kv_type(gf, id) != GGUF_TYPE_FLOAT32) throw std::runtime_error(path + " has no " + key);
        return gguf_get_val_f32(gf, id);
    }

    std::string text(const char * key) const {
        const int64_t id = gguf_find_key(gf, key);
        return id < 0 || gguf_get_kv_type(gf, id) != GGUF_TYPE_STRING ? "" : gguf_get_val_str(gf, id);
    }

    std::vector<std::string> texts(const char * key) const {
        std::vector<std::string> out;
        const int64_t            id = gguf_find_key(gf, key);
        if (id < 0 || gguf_get_kv_type(gf, id) != GGUF_TYPE_ARRAY || gguf_get_arr_type(gf, id) != GGUF_TYPE_STRING) return out;
        for (size_t i = 0; i < gguf_get_arr_n(gf, id); i++) out.emplace_back(gguf_get_arr_str(gf, id, i));
        return out;
    }

    std::vector<int> ints(const char * key) const {
        const int64_t id = gguf_find_key(gf, key);
        if (id < 0 || gguf_get_kv_type(gf, id) != GGUF_TYPE_ARRAY || gguf_get_arr_type(gf, id) != GGUF_TYPE_INT32) throw std::runtime_error(path + " has no " + key);
        const int32_t * d = (const int32_t *) gguf_get_arr_data(gf, id);
        return { d, d + gguf_get_arr_n(gf, id) };
    }

  private:
    void fill(Device * dev) {
        buffer = ggml_backend_alloc_ctx_tensors(ctx, dev->gpu);
        if (!buffer) throw std::runtime_error("out of memory loading " + path);
        ggml_backend_buffer_set_usage(buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        std::ifstream     in(path, std::ios::binary);
        std::vector<char> data;
        for (int64_t i = 0; i < gguf_get_n_tensors(gf); i++) {
            ggml_tensor * t = ggml_get_tensor(ctx, gguf_get_tensor_name(gf, i));
            data.resize(ggml_nbytes(t));
            in.seekg((std::streamoff) (gguf_get_data_offset(gf) + gguf_get_tensor_offset(gf, i)));
            in.read(data.data(), (std::streamsize) data.size());
            if (!in) throw std::runtime_error(path + " is cut short");
            ggml_backend_tensor_set(t, data.data(), 0, data.size());
        }
    }

    void close() {
        if (buffer) ggml_backend_buffer_free(buffer);
        if (gf) gguf_free(gf);
        if (ctx) ggml_free(ctx);
        buffer = nullptr;
        gf     = nullptr;
        ctx    = nullptr;
    }
};

// one graph: add inputs with their data, build, run, read the outputs back
struct Graph {
    ggml_context * ctx;
    Device &       dev;

    explicit Graph(Device & d) : dev(d) {
        ggml_init_params p{ ggml_tensor_overhead() * 4096 + ggml_graph_overhead_custom(4096, false), nullptr, true };
        ctx = ggml_init(p);
    }

    ~Graph() {
        ggml_backend_sched_reset(dev.sched);
        ggml_free(ctx);
    }

    Graph(const Graph &)             = delete;
    Graph & operator=(const Graph &) = delete;

    // data has to stay alive until run
    ggml_tensor * input(const void * data, ggml_type type, int64_t a, int64_t b = 1, int64_t c = 1, int64_t d = 1) {
        ggml_tensor * t = ggml_new_tensor_4d(ctx, type, a, b, c, d);
        ggml_set_input(t);
        inputs.push_back({ t, data });
        return t;
    }

    void run(const std::vector<ggml_tensor *> & outs) {
        ggml_cgraph * gr = ggml_new_graph_custom(ctx, 4096, false);
        for (ggml_tensor * t : outs) {
            ggml_set_output(t);
            ggml_build_forward_expand(gr, t);
        }
        ggml_backend_sched_reset(dev.sched);
        if (!ggml_backend_sched_alloc_graph(dev.sched, gr)) throw std::runtime_error("out of memory converting the voice");
        for (auto & [t, data] : inputs)
            if (t->buffer) ggml_backend_tensor_set(t, data, 0, ggml_nbytes(t));
        if (ggml_backend_sched_graph_compute(dev.sched, gr) != GGML_STATUS_SUCCESS) throw std::runtime_error("the voice model failed to run");
    }

    static void read(ggml_tensor * t, std::vector<float> & out) {
        out.resize(ggml_nelements(t));
        ggml_backend_tensor_get(t, out.data(), 0, ggml_nbytes(t));
    }

    static std::vector<float> read(ggml_tensor * t) {
        std::vector<float> out;
        read(t, out);
        return out;
    }

    ggml_tensor * linear(ggml_tensor * x, ggml_tensor * w, ggml_tensor * b) { return ggml_add(ctx, ggml_mul_mat(ctx, w, x), b); }
    ggml_tensor * norm(ggml_tensor * x, ggml_tensor * w, ggml_tensor * b, float eps) { return ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, x, eps), w), b); }
    ggml_tensor * swap(ggml_tensor * x) { return ggml_cont(ctx, ggml_permute(ctx, x, 1, 0, 2, 3)); }
    ggml_tensor * per_channel(ggml_tensor * v) { return ggml_reshape_3d(ctx, v, 1, 1, ggml_nelements(v)); }

    // linear interpolation along ne1, as torch does it without aligned corners
    ggml_tensor * stretch_rows(ggml_tensor * x, int size) {
        const int n    = (int) x->ne[1];
        auto &    low  = rows.emplace_back(size), & high = rows.emplace_back(size);
        auto &    mix  = blends.emplace_back(size), & rest = blends.emplace_back(size);
        const double step = (double) n / size;
        for (int i = 0; i < size; i++) {
            const double at = std::max(0.0, (i + 0.5) * step - 0.5);
            low[i]          = std::min((int) at, n - 1);
            high[i]         = std::min(low[i] + 1, n - 1);
            mix[i]          = (float) (at - low[i]);
            rest[i]         = 1.0f - mix[i];
        }
        ggml_tensor * a = ggml_get_rows(ctx, x, input(low.data(), GGML_TYPE_I32, size)), * b = ggml_get_rows(ctx, x, input(high.data(), GGML_TYPE_I32, size));
        return ggml_add(ctx, ggml_mul(ctx, a, input(rest.data(), GGML_TYPE_F32, 1, size)), ggml_mul(ctx, b, input(mix.data(), GGML_TYPE_F32, 1, size)));
    }

  private:
    struct In {
        ggml_tensor * t;
        const void *  data;
    };
    std::vector<In>                  inputs;
    std::deque<std::vector<int32_t>>  rows;
    std::deque<std::vector<float>>    blends;
};

}  // namespace hsvc
