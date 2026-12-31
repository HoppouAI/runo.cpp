#include "common/graph.h"

#include "common/backend.h"
#include "common/log.h"

#include <cstdlib>
#include <cstring>

namespace yue2 {

GraphRunner::GraphRunner(int max_nodes, bool direct) : max_nodes_(max_nodes), direct_(direct && !std::getenv("YUE2_SCHED")) {
    ctx_size_ = ggml_tensor_overhead() * (size_t) max_nodes * 2 + ggml_graph_overhead_custom((size_t) max_nodes, false);
    ctx_buf_  = malloc(ctx_size_);
}

GraphRunner::~GraphRunner() {
    release();
    free(ctx_buf_);
}

void GraphRunner::release() {
    if (ctx_) {
        ggml_free(ctx_);
        ctx_ = nullptr;
    }
    if (sched_) {
        ggml_backend_sched_free(sched_);
        sched_ = nullptr;
    }
    if (galloc_) {
        ggml_gallocr_free(galloc_);
        galloc_ = nullptr;
    }
}

size_t GraphRunner::buffer_bytes() const {
    if (galloc_) {
        return ggml_gallocr_get_buffer_size(galloc_, 0);
    }
    if (!sched_) {
        return 0;
    }
    size_t total = 0;
    for (int i = 0; i < ggml_backend_sched_get_n_backends(sched_); i++) {
        total += ggml_backend_sched_get_buffer_size(sched_, ggml_backend_sched_get_backend(sched_, i));
    }
    return total;
}

struct ggml_context * GraphRunner::begin() {
    if (ctx_) {
        ggml_free(ctx_);
    }
    struct ggml_init_params params = { ctx_size_, ctx_buf_, true };
    ctx_                           = ggml_init(params);
    return ctx_;
}

struct ggml_cgraph * GraphRunner::new_graph() {
    return ggml_new_graph_custom(ctx_, (size_t) max_nodes_, false);
}

bool GraphRunner::alloc(struct ggml_cgraph * graph) {
    // each graph shape gets checked once, decode, prefill and nar all have different node counts
    if (direct_ && checked_.insert(ggml_graph_n_nodes(graph)).second) {
        ggml_backend_t main = backend().main();
        for (int i = 0; i < ggml_graph_n_nodes(graph) && direct_; i++) {
            struct ggml_tensor * node = ggml_graph_node(graph, i);
            if (!ggml_backend_supports_op(main, node)) {
                LOG_INFO("%s cannot run %s, using the scheduler", ggml_backend_name(main), ggml_op_desc(node));
                direct_ = false;
            }
        }
        if (!direct_ && galloc_) {
            ggml_gallocr_free(galloc_);
            galloc_ = nullptr;
        }
    }
    if (direct_) {
        if (!galloc_) {
            galloc_ = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend().main()));
        }
        size_t before = buffer_bytes();
        if (!ggml_gallocr_alloc_graph(galloc_, graph)) {
            LOG_ERROR("graph allocation failed (%d nodes)", ggml_graph_n_nodes(graph));
            // a failed plan would look valid to the next try
            ggml_gallocr_free(galloc_);
            galloc_ = nullptr;
            return false;
        }
        if (buffer_bytes() != before) {
            LOG_DEBUG("compute buffer: %.1f MiB (%d nodes)", buffer_bytes() / (1024.0 * 1024.0), ggml_graph_n_nodes(graph));
        }
        return true;
    }
    if (!sched_) {
        sched_ = backend_new_sched(max_nodes_);
    }
    size_t before = buffer_bytes();
    ggml_backend_sched_reset(sched_);
    if (!ggml_backend_sched_alloc_graph(sched_, graph)) {
        LOG_ERROR("graph allocation failed (%d nodes)", ggml_graph_n_nodes(graph));
        ggml_backend_sched_free(sched_);
        sched_ = nullptr;
        return false;
    }
    size_t after = buffer_bytes();
    if (after != before) {
        LOG_DEBUG("compute buffers: %.1f MiB (%d nodes)", after / (1024.0 * 1024.0), ggml_graph_n_nodes(graph));
    }
    return true;
}

bool GraphRunner::compute(struct ggml_cgraph * graph) {
    enum ggml_status status = direct_ ? ggml_backend_graph_compute(backend().main(), graph) : ggml_backend_sched_graph_compute(sched_, graph);
    if (status != GGML_STATUS_SUCCESS) {
        LOG_ERROR("graph compute failed: %s", ggml_status_to_string(status));
        return false;
    }
    return true;
}

void GraphRunner::set_input(struct ggml_tensor * t, const void * data, size_t bytes) {
    // cuda stages pageable copies before returning, vulkan may read the host pointer later so it stays sync
    if (direct_ && strncmp(ggml_backend_name(backend().main()), "CUDA", 4) == 0) {
        ggml_backend_tensor_set_async(backend().main(), t, data, 0, bytes);
    } else {
        ggml_backend_tensor_set(t, data, 0, bytes);
    }
}

void GraphRunner::reset() {
    if (sched_) {
        ggml_backend_sched_reset(sched_);
    }
}

void tensor_set(struct ggml_tensor * t, const void * data, size_t bytes) {
    ggml_backend_tensor_set(t, data, 0, bytes);
}

void tensor_get(const struct ggml_tensor * t, void * data, size_t bytes) {
    ggml_backend_tensor_get(t, data, 0, bytes);
}

void tensor_set_f32(struct ggml_tensor * t, const std::vector<float> & data) {
    ggml_backend_tensor_set(t, data.data(), 0, data.size() * sizeof(float));
}

void tensor_set_i32(struct ggml_tensor * t, const std::vector<int32_t> & data) {
    ggml_backend_tensor_set(t, data.data(), 0, data.size() * sizeof(int32_t));
}

std::vector<float> tensor_get_f32(const struct ggml_tensor * t) {
    std::vector<float> out((size_t) ggml_nelements(t));
    ggml_backend_tensor_get(t, out.data(), 0, out.size() * sizeof(float));
    return out;
}

struct ggml_tensor * graph_input(struct ggml_context *, struct ggml_tensor * t, const char * name) {
    ggml_set_name(t, name);
    ggml_set_input(t);
    return t;
}

struct ggml_tensor * graph_output(struct ggml_tensor * t, const char * name) {
    ggml_set_name(t, name);
    ggml_set_output(t);
    return t;
}

}  // namespace yue2
