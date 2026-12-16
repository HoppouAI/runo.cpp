#pragma once
// ER-SDE-Solver-3 (arXiv 2309.06169), same math as comfyui's er_sde sampler for flow models.

#include "../philox.h"
#include "solver-interface.h"

#include <cmath>
#include <vector>

static double er_sde_scale(double x) {
    return x * (std::exp(std::pow(x, 0.3)) + 10.0);
}

static void solver_er_sde_step(float *       xt,
                               const float * vt,
                               float         t_curr,
                               float         t_prev,
                               int           n,
                               SolverState & state,
                               SolverModelFn /*model_fn*/,
                               float * /*vt_buf*/) {
    // t=1 has an infinite lambda, comfy nudges the first sigma the same way
    double ts      = t_curr >= 1.0f ? 1.0 - 1e-4 : (double) t_curr;
    double tp      = t_prev;
    double lam_s   = ts / (1.0 - ts);
    double lam_t   = tp / (1.0 - tp);
    double alpha_s = 1.0 - ts;
    double alpha_t = 1.0 - tp;
    double sc_t    = er_sde_scale(lam_t);
    double r       = sc_t / er_sde_scale(lam_s);

    std::vector<float> x0(n);
    for (int i = 0; i < n; i++) {
        x0[i] = xt[i] - vt[i] * t_curr;
    }

    double c_x = alpha_t / alpha_s * r;
    double c_0 = alpha_t * (1.0 - r);
    for (int i = 0; i < n; i++) {
        xt[i] = (float) (c_x * xt[i] + c_0 * x0[i]);
    }

    size_t hist = state.er_lambdas.size();
    if (hist >= 1) {
        double dt  = lam_t - lam_s;
        double h   = -dt / 200.0;
        double s   = 0.0;
        double s_u = 0.0;
        for (int k = 0; k < 200; k++) {
            double p  = lam_t + k * h;
            double sp = er_sde_scale(p);
            s += 1.0 / sp;
            s_u += (p - lam_s) / sp;
        }
        s *= h;
        s_u *= h;

        double             c_2   = alpha_t * (dt + s * sc_t);
        double             den_2 = lam_s - state.er_lambdas[hist - 1];
        std::vector<float> d(n);
        for (int i = 0; i < n; i++) {
            d[i] = (float) ((x0[i] - state.er_x0[i]) / den_2);
            xt[i] += (float) (c_2 * d[i]);
        }

        if (hist >= 2) {
            double c_3   = alpha_t * (dt * dt / 2.0 + s_u * sc_t);
            double den_3 = (lam_s - state.er_lambdas[hist - 2]) / 2.0;
            for (int i = 0; i < n; i++) {
                xt[i] += (float) (c_3 * (d[i] - state.er_x0_d[i]) / den_3);
            }
        }
        state.er_x0_d = std::move(d);
    }

    double var = lam_t * lam_t - lam_s * lam_s * r * r;
    double c_n = var > 0.0 ? alpha_t * std::sqrt(var) : 0.0;
    for (int b = 0; b < state.batch_n; b++) {
        std::vector<float> fresh(state.n_per);
        philox_randn(state.seeds[b] + state.step_index + 1, fresh.data(), state.n_per, true);
        for (int i = 0; i < state.n_per; i++) {
            xt[b * state.n_per + i] += (float) (c_n * fresh[i]);
        }
    }

    state.er_x0 = std::move(x0);
    state.er_lambdas.push_back(lam_s);
}
