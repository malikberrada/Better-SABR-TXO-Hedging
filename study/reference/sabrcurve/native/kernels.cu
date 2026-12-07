#include "model.h"
extern "C" __global__ void sc_factor(int n, int steps, const double *z, const double *u,
                                     const double *weights, const double *variance, double bridge,
                                     double eta, const double *cap_norm, double *out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n * steps)
        out[i] = factor_cell(i % n, i / n, n, z, u, weights, variance, bridge, eta, cap_norm);
}
extern "C" __global__ void sc_moment(int n, int steps, int log_mode, double dt, double rho,
                                     const double *z, const double *factors, const double *curve,
                                     double *mean, double *variance) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p < n)
        moment_path(p, n, steps, log_mode, dt, rho, z, factors, curve, mean, variance);
}
extern "C" __global__ void sc_quote(int n, int count, int log_mode, int hedge, const double *mean,
                                    const double *variance, const int *rows, const int *hedge_rows,
                                    const int *sides, const double *strikes, double *out) {
    int q = blockIdx.x, lane = threadIdx.x;
    if (q >= count)
        return;
    __shared__ Totals block[128];
    Totals sum = {0, 0, 0, 0, 0};
    for (int p = lane; p < n; p += blockDim.x) {
        int i = rows[q] * n + p, h = hedge_rows[q] * n + p;
        Totals a = payoff_terms(log_mode, sides[q], strikes[q], mean[i], variance[i], mean[h],
                                variance[h], hedge);
        sum.price += a.price;
        sum.covariance += a.covariance;
        sum.variance += a.variance;
        sum.delta += a.delta;
        sum.fwd_cov += a.fwd_cov;
    }
    block[lane] = sum;
    __syncthreads();
    for (int stride = 64; stride; stride /= 2) {
        if (lane < stride) {
            block[lane].price += block[lane + stride].price;
            block[lane].covariance += block[lane + stride].covariance;
            block[lane].variance += block[lane + stride].variance;
            block[lane].delta += block[lane + stride].delta;
            block[lane].fwd_cov += block[lane + stride].fwd_cov;
        }
        __syncthreads();
    }
    if (lane == 0) {
        out[3 * q] = block[0].price / n;
        out[3 * q + 1] =
            hedge && block[0].variance > 0.0
                ? (block[0].covariance - (block[0].delta / n) * (block[0].fwd_cov - block[0].variance)) /
                      block[0].variance
                : block[0].delta / n;
        out[3 * q + 2] = block[0].delta / n;
    }
}

extern "C" __global__ void sc_fft(int n, int steps, int size, const double *z, const double *u,
                                  const int *perm, const double *tr, const double *ti, const double *kr,
                                  const double *ki, const double *var, const double *norm, double bridge,
                                  double eta, double *out) {
    int p = blockIdx.x, lane = threadIdx.x;
    if (p >= n)
        return;
    extern __shared__ double work[];
    double *re = work;
    double *im = work + size;
    for (int i = lane; i < size; i += blockDim.x) {
        re[perm[i]] = i < steps ? z[i * n + p] : 0.0;
        im[perm[i]] = 0.0;
    }
    __syncthreads();
    for (int len = 2; len <= size; len *= 2) {
        for (int j = lane; j < size / 2; j += blockDim.x)
            fft_pair(j, len, size, 0, re, im, tr, ti);
        __syncthreads();
    }
    for (int i = lane; i < size; i += blockDim.x)
        spectrum_product(i, re, im, kr, ki);
    __syncthreads();
    for (int i = lane; i < size; i += blockDim.x)
        reverse_pair(i, perm, re, im);
    __syncthreads();
    for (int len = 2; len <= size; len *= 2) {
        for (int j = lane; j < size / 2; j += blockDim.x)
            fft_pair(j, len, size, 1, re, im, tr, ti);
        __syncthreads();
    }
    for (int t = lane; t < steps; t += blockDim.x)
        out[t * n + p] = finished_factor(t, p, n, size, re, u, var, norm, bridge, eta);
}

extern "C" __global__ void sc_scenario(int rows, int paths, const double *options, const int *sides,
                                       const double *shocks, const double *dvol, const double *denom,
                                       double *out) {
    int i = blockIdx.x, lane = threadIdx.x;
    if (i >= rows) return;
    __shared__ ScenarioTerms group[128];
    ScenarioTerms sum = {0., 0.};
    for (int j=lane; j<paths; j+=blockDim.x) {
        ScenarioTerms v = one_scenario(options+5*i, sides[i], shocks+5*j, dvol[i*paths+j]);
        sum.up += v.up;
        sum.down += v.down;
    }
    group[lane] = sum;
    __syncthreads();
    for (int step=64; step; step/=2) {
        if (lane < step) {
            group[lane].up += group[lane+step].up;
            group[lane].down += group[lane+step].down;
        }
        __syncthreads();
    }
    if (lane == 0) scenario_finish(group[0], denom, out+2*i);
}
extern "C" __global__ void sc_project(int rows, int columns, const int *sides, const double *delta,
                                      const double *x, const double *beta, double *out) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < rows) out[i] = projected_hedge(columns, sides[i], delta[i], x+i*columns, beta);
}

extern "C" __global__ void sc_surface(int options, int paths, double expiry,
                    const double *contracts, const int *sides, const double *forward,
                    const double *iv, double *out) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < options * 2 * paths) {
        const int i = idx / (2 * paths), k = idx % (2 * paths), j = k % paths;
        out[idx] = surface_move(contracts + 4*i, sides[i], expiry, forward[j],
                               iv[i*paths+j], k < paths ? 1. : -1.);
    }
}
