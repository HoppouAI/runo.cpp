#pragma once
// explicit midpoint, 2 nfe per step, same rule the yue2 renderer uses

#include "solver-interface.h"

#include <vector>

static void solver_midpoint_step(float *       xt,
                                 const float * vt,
                                 float         t_curr,
                                 float         t_prev,
                                 int           n,
                                 SolverState & state,
                                 SolverModelFn model_fn,
                                 float *       vt_buf) {
    float dt = t_curr - t_prev;
    if (!model_fn) {
        for (int i = 0; i < n; i++) {
            xt[i] -= vt[i] * dt;
        }
        return;
    }
    state.mid_xt.resize(n);
    for (int i = 0; i < n; i++) {
        state.mid_xt[i] = xt[i] - vt[i] * (0.5f * dt);
    }
    model_fn(state.mid_xt.data(), t_curr - 0.5f * dt);
    for (int i = 0; i < n; i++) {
        xt[i] -= vt_buf[i] * dt;
    }
}
