#pragma once
#ifdef __CUDACC__
#define INLINE __device__ __forceinline__
#else
#include <math.h>
#define INLINE static inline
#endif

INLINE double gaussian_cdf(double x) { return 0.5 * erfc(-0.7071067811865475244 * x); }
INLINE double gaussian_pdf(double x) { return 0.39894228040143267794 * exp(-0.5 * x * x); }

// Day-major storage lets all lanes at a time step read neighboring paths.
INLINE double factor_cell(int p, int t, int n, const double *z, const double *u, const double *kernel,
                          const double *variance, double bridge, double eta, const double *cap_norm) {
    double x = t > 0 ? bridge * u[(t - 1) * n + p] : 0.0;
    for (int j = 0; j < t; ++j)
        x += kernel[j] * z[(t - j - 1) * n + p];
    // Bounded variance gives finite second moments for the covariance hedge.
    return exp(fmin(2.4849066497880003548, eta * x - 0.5 * eta * eta * variance[t])) / cap_norm[t];
}

INLINE void moment_path(int p, int n, int steps, int log_mode, double dt, double rho, const double *z,
                        const double *factors, const double *curve, double *mean, double *variance) {
    double common = 0.0, integrated = 0.0;
    for (int t = 0; t < steps; ++t) {
        int i = t * n + p;
        double dv = curve[t] * factors[i] * dt;
        common += sqrt(dv) * z[i];
        integrated += dv;
        mean[i] = log_mode ? exp(rho * common - 0.5 * rho * rho * integrated) : rho * common;
        variance[i] = (1.0 - rho * rho) * integrated;
    }
}

// Price the requested side directly to avoid cancellation in small OTM options.
INLINE double vanilla(int log_mode, int side, double f, double k, double v, double *delta) {
    double s = sqrt(v);
    if (s <= 1e-15) {
        *delta = f == k ? 0.5 * side : (side * (f - k) > 0.0 ? (double)side : 0.0);
        return fmax(side * (f - k), 0.0);
    }
    if (log_mode) {
        double d1 = log(f / k) / s + 0.5 * s, d2 = d1 - s;
        *delta = side * gaussian_cdf(side * d1);
        return fmax(0.0, side * (f * gaussian_cdf(side * d1) - k * gaussian_cdf(side * d2)));
    }
    double d = (f - k) / s;
    *delta = side * gaussian_cdf(side * d);
    return fmax(0.0, side * (f - k) * gaussian_cdf(side * d) + s * gaussian_pdf(d));
}

struct Totals {
    double price, covariance, variance, delta, fwd_cov;
};

INLINE Totals payoff_terms(int log_mode, int side, double k, double m, double v, double mh, double vh,
                           int hedge) {
    Totals r;
    double d;
    r.price = vanilla(log_mode, side, m, k, v, &d);
    r.delta = log_mode ? m * d : d;
    r.covariance = 0.0;
    r.variance = 0.0;
    r.fwd_cov = 0.0;
    if (hedge) {
        double centered = log_mode ? mh - 1.0 : mh;
        if (log_mode) {
            double ignored;
            double tilted = vanilla(1, side, m * exp(vh), k, v, &ignored);
            r.covariance = centered * r.price + mh * (tilted - r.price);
            r.variance = centered * centered + mh * mh * expm1(vh);
            r.fwd_cov = centered * (m - 1.0) + mh * m * expm1(vh);
        } else {
            r.covariance = centered * r.price + vh * d;
            r.variance = centered * centered + vh;
            r.fwd_cov = centered * m + vh;
        }
    }
    return r;
}

INLINE void fft_pair(int index, int length, int size, int inverse, double *re, double *im,
                     const double *tw_re, const double *tw_im) {
    int half = length / 2, offset = index % half, a = (index / half) * length + offset, b = a + half;
    int tw = offset * (size / length);
    double wr = tw_re[tw], wi = inverse ? -tw_im[tw] : tw_im[tw];
    double r = wr * re[b] - wi * im[b], i = wr * im[b] + wi * re[b];
    re[b] = re[a] - r;
    im[b] = im[a] - i;
    re[a] += r;
    im[a] += i;
}
INLINE void spectrum_product(int i, double *re, double *im, const double *kr, const double *ki) {
    double r = re[i] * kr[i] - im[i] * ki[i], v = re[i] * ki[i] + im[i] * kr[i];
    re[i] = r;
    im[i] = v;
}
INLINE void reverse_pair(int i, const int *permutation, double *re, double *im) {
    int j = permutation[i];
    if (i < j) {
        double r = re[i], v = im[i];
        re[i] = re[j];
        im[i] = im[j];
        re[j] = r;
        im[j] = v;
    }
}
INLINE double finished_factor(int t, int p, int n, int size, const double *re, const double *u,
                              const double *variance, const double *norm, double bridge, double eta) {
    double x = t == 0 ? 0.0 : re[t - 1] / size + bridge * u[(t - 1) * n + p];
    return exp(fmin(2.4849066497880003548, eta * x - 0.5 * eta * eta * variance[t])) / norm[t];
}

struct ScenarioTerms {
    double up, down;
};

// A time-zero mark and a closing smile accompany each strike. A scenario
// supplies a normalized TX move and the simultaneous change of ATM volatility.
INLINE ScenarioTerms one_scenario(const double *option, int side, const double *shock, double dv) {
    const double shift = dv + option[3] * shock[0];
    const double vol_up = fmax(.02, fmin(2.3, option[2] + shift));
    const double vol_down = fmax(.02, fmin(2.3, option[2] - shift));
    double delta;
    double up = vanilla(1, side, shock[1], option[0], option[1]*vol_up*vol_up, &delta);
    double down = vanilla(1, side, shock[2], option[0], option[1]*vol_down*vol_down, &delta);
    return {(up-option[4])*shock[3], (down-option[4])*shock[4]};
}
INLINE void scenario_finish(ScenarioTerms sum, const double *denom, double *out) {
    out[0] = fmax(-1.3, fmin(1.3, sum.up/fmax(denom[0],1e-12)));
    out[1] = fmax(-1.3, fmin(1.3, (sum.up+sum.down)/fmax(denom[0]+denom[1],1e-12)));
}
INLINE double projected_hedge(int columns, int side, double delta, const double *x, const double *beta) {
    for (int j=0; j<columns; ++j)
        delta += x[j]*beta[j];
    return side == 1 ? fmin(1., fmax(0., delta)) : fmin(0., fmax(-1., delta));
}

// Option-major, followed by the observed and reflected shocks for each strike.
INLINE double surface_move(const double *contract, int side, double expiry,
                           double forward_shift, double vol_shift, double sign) {
    const double log_forward = sign * forward_shift;
    const double forward = exp(log_forward);
    const double vol = fmin(1.75, fmax(.025, contract[1] * exp(sign * vol_shift)
                                          - contract[2] * log_forward));
    const double w = fmax(vol * sqrt(expiry), 1.e-12);
    const double d1 = log(forward / contract[0]) / w + .5 * w;
    const double price = side * (forward * gaussian_cdf(side * d1)
                              - contract[0] * gaussian_cdf(side * (d1 - w)));
    return price - contract[3];
}
