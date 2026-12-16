#pragma once
// profile.h: time an allocated graph operator by operator
//
// Runs the graph node by node, waiting for the device after each, and reports the time per
// operator and tensor shape. Fusions between neighbouring nodes do not happen in this mode,
// so the sum is an upper bound of the unprofiled run. Every node runs several times per wait. The graph must have been computed once
// (inputs set, kernels warm).

#include "ggml-backend.h"
#include "ggml-impl.h"  // struct ggml_cgraph
#include "ggml.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

static void profile_graph(ggml_backend_sched_t sched, struct ggml_cgraph * graph, int top) {
    using clock = std::chrono::steady_clock;

    struct Row {
        double seconds = 0;
        int    count   = 0;
    };

    std::map<std::string, Row> rows;
    double                     total = 0;
    for (int i = 0; i < ggml_graph_n_nodes(graph); i++) {
        struct ggml_tensor * node    = ggml_graph_node(graph, i);
        ggml_backend_t       backend = ggml_backend_sched_get_tensor_backend(sched, node);
        // A one-node slice of the graph (what ggml's internal ggml_graph_view returns).
        struct ggml_cgraph   view    = *graph;
        view.size                    = 0;
        view.n_nodes                 = 1;
        view.n_leafs                 = 0;
        view.nodes                   = graph->nodes + i;
        view.leafs                   = NULL;
        view.uid                     = 0;
        // Several runs per wait, so that the wait itself weighs little. Values are not
        // meaningful afterwards (an operator may write over its own input).
        const int repeats            = 8;
        auto      started            = clock::now();
        for (int run = 0; run < repeats; run++) {
            ggml_backend_graph_compute_async(backend, &view);
        }
        ggml_backend_synchronize(backend);
        double seconds = std::chrono::duration<double>(clock::now() - started).count() / repeats;
        char   key[160];
        snprintf(key, sizeof(key), "%-8s %-16s [%5lld %5lld %4lld]", ggml_backend_name(backend), ggml_op_desc(node),
                 (long long) node->ne[0], (long long) node->ne[1], (long long) node->ne[2]);
        rows[key].seconds += seconds;
        rows[key].count++;
        total += seconds;
    }
    std::vector<std::pair<std::string, Row>> sorted(rows.begin(), rows.end());
    std::sort(sorted.begin(), sorted.end(), [](auto & a, auto & b) { return a.second.seconds > b.second.seconds; });
    fprintf(stderr, "[profile] %d nodes, node-by-node total %.3f s\n", ggml_graph_n_nodes(graph), total);
    for (size_t i = 0; i < sorted.size() && i < (size_t) top; i++) {
        fprintf(stderr, "[profile] %7.1f ms  x%-3d %s\n", sorted[i].second.seconds * 1e3, sorted[i].second.count,
                sorted[i].first.c_str());
    }
}
