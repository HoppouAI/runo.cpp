#pragma once

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"

#include <cstddef>
#include <cstdint>
#include <set>
#include <vector>

namespace yue2 {

// Owns a building context plus a scheduler (or a plain allocator in direct mode), graphs are rebuilt per compute.
class GraphRunner {
  public:
    // direct skips the scheduler when every op runs on the main backend, it costs ~1 ms per graph otherwise
    explicit GraphRunner(int max_nodes, bool direct = false);
    ~GraphRunner();
    GraphRunner(const GraphRunner &)             = delete;
    GraphRunner & operator=(const GraphRunner &) = delete;

    struct ggml_context * begin();
    struct ggml_cgraph *  new_graph();
    bool                  alloc(struct ggml_cgraph * graph);
    bool                  compute(struct ggml_cgraph * graph);
    // queued on the compute stream in direct mode, so small inputs do not each wait for a sync
    void                  set_input(struct ggml_tensor * t, const void * data, size_t bytes);
    void                  reset();
    void                  release();  // frees the compute buffers, the next alloc recreates them
    size_t                buffer_bytes() const;
    ggml_backend_sched_t  sched() const { return sched_; }
    int                   max_nodes() const { return max_nodes_; }

  private:
    int                   max_nodes_ = 0;
    size_t                ctx_size_  = 0;
    void *                ctx_buf_   = nullptr;
    struct ggml_context * ctx_       = nullptr;
    ggml_backend_sched_t  sched_     = nullptr;
    ggml_gallocr_t        galloc_    = nullptr;
    bool                  direct_    = false;
    std::set<int>         checked_;
};

void tensor_set(struct ggml_tensor * t, const void * data, size_t bytes);
void tensor_get(const struct ggml_tensor * t, void * data, size_t bytes);
void tensor_set_f32(struct ggml_tensor * t, const std::vector<float> & data);
void tensor_set_i32(struct ggml_tensor * t, const std::vector<int32_t> & data);
std::vector<float> tensor_get_f32(const struct ggml_tensor * t);

// Marks a tensor as graph input with a name so it can be located after allocation.
struct ggml_tensor * graph_input(struct ggml_context * ctx, struct ggml_tensor * t, const char * name);
struct ggml_tensor * graph_output(struct ggml_tensor * t, const char * name);

}  // namespace yue2
