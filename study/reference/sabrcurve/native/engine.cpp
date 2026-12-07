#include "model.h"
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif

API void sc_factor(int n, int steps, const double *z, const double *u, const double *weights,
                   const double *variance, double bridge, double eta, const double *cap_norm,
                   double *out) {
    for (int t = 0; t < steps; ++t)
        for (int p = 0; p < n; ++p)
            out[t * n + p] = factor_cell(p, t, n, z, u, weights, variance, bridge, eta, cap_norm);
}

API void sc_moment(int n, int steps, int log_mode, double dt, double rho, const double *z,
                   const double *factors, const double *curve, double *mean, double *variance) {
    for (int p = 0; p < n; ++p)
        moment_path(p, n, steps, log_mode, dt, rho, z, factors, curve, mean, variance);
}

API void sc_quote(int n, int count, int log_mode, int hedge, const double *mean, const double *variance,
                  const int *rows, const int *hedge_rows, const int *sides, const double *strikes,
                  double *out) {
    for (int q = 0; q < count; ++q) {
        Totals sum = {0, 0, 0, 0, 0};
        for (int p = 0; p < n; ++p) {
            int i = rows[q] * n + p, h = hedge_rows[q] * n + p;
            Totals a = payoff_terms(log_mode, sides[q], strikes[q], mean[i], variance[i], mean[h],
                                    variance[h], hedge);
            sum.price += a.price;
            sum.covariance += a.covariance;
            sum.variance += a.variance;
            sum.delta += a.delta;
            sum.fwd_cov += a.fwd_cov;
        }
        out[3 * q] = sum.price / n;
        out[3 * q + 1] =
            hedge && sum.variance > 0.0
                ? (sum.covariance - (sum.delta / n) * (sum.fwd_cov - sum.variance)) / sum.variance
                : sum.delta / n;
        out[3 * q + 2] = sum.delta / n;
    }
}

API void sc_fft(int n, int steps, int size, const double *z, const double *u, const int *perm,
                const double *tr, const double *ti, const double *kr, const double *ki,
                const double *var, const double *norm, double bridge, double eta, double *out) {
    // The dispatcher limits this per-path workspace to a 2048-point transform.
    double re[2048], im[2048];
    for (int p = 0; p < n; ++p) {
        for (int i = 0; i < size; ++i) {
            re[perm[i]] = i < steps ? z[i * n + p] : 0.0;
            im[perm[i]] = 0.0;
        }
        for (int len = 2; len <= size; len *= 2)
            for (int j = 0; j < size / 2; ++j)
                fft_pair(j, len, size, 0, re, im, tr, ti);
        for (int i = 0; i < size; ++i)
            spectrum_product(i, re, im, kr, ki);
        for (int i = 0; i < size; ++i)
            reverse_pair(i, perm, re, im);
        for (int len = 2; len <= size; len *= 2)
            for (int j = 0; j < size / 2; ++j)
                fft_pair(j, len, size, 1, re, im, tr, ti);
        for (int t = 0; t < steps; ++t)
            out[t * n + p] = finished_factor(t, p, n, size, re, u, var, norm, bridge, eta);
    }
}

API void sc_scenario(int rows, int paths, const double *options, const int *sides, const double *shocks,
                     const double *dvol, const double *denom, double *out) {
    for (int i=0; i<rows; ++i) {
        ScenarioTerms sum = {0., 0.};
        for (int j=0; j<paths; ++j) {
            ScenarioTerms v = one_scenario(options+5*i, sides[i], shocks+5*j, dvol[i*paths+j]);
            sum.up += v.up;
            sum.down += v.down;
        }
        scenario_finish(sum, denom, out+2*i);
    }
}
API void sc_project(int rows, int columns, const int *sides, const double *delta, const double *x,
                    const double *beta, double *out) {
    for (int i=0; i<rows; ++i)
        out[i] = projected_hedge(columns, sides[i], delta[i], x+i*columns, beta);
}

API void sc_surface(int options, int paths, double expiry, const double *contracts,
                    const int *sides, const double *forward, const double *iv, double *out) {
    for (int i = 0; i < options; ++i) {
        for (int k = 0; k < 2 * paths; ++k) {
            const int j = k % paths;
            out[i * 2 * paths + k] = surface_move(contracts + 4*i, sides[i], expiry,
                    forward[j], iv[i*paths + j], k < paths ? 1. : -1.);
        }
    }
}
