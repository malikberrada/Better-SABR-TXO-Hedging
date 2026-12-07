"""Published first-order Hagan lognormal approximation and two SABR hedge ratios."""

import numpy as np
from scipy.optimize import least_squares
from scipy.special import ndtr


def black(f, k, t, sigma, side):
    w = np.maximum(np.asarray(sigma) * np.sqrt(t), 1e-12)
    d1 = np.log(f / k) / w + 0.5 * w
    return side * (f * ndtr(side * d1) - k * ndtr(side * (d1 - w)))


def iv(f, k, t, price, side):
    f, k, t, price, side = np.broadcast_arrays(f, k, t, price, side)
    valid = (
        (price >= np.maximum(side * (f - k), 0))
        & (price < np.where(side == 1, f, k))
        & (t > 0)
    )
    lo = np.zeros(f.shape)
    hi = np.full(f.shape, 5.0)
    valid &= price <= black(f, k, t, hi, side)
    for _ in range(42):
        mid = (lo + hi) * 0.5
        lower = black(f, k, t, mid, side) < price
        lo = np.where(lower, mid, lo)
        hi = np.where(lower, hi, mid)
    return np.where(valid, (lo + hi) * 0.5, np.nan)


def hagan(f, k, t, a, beta, rho, nu):
    # a is alpha measured as relative volatility at this forward.
    log_fk = np.log(f / k)
    b = 1 - beta
    scale = a * np.exp(0.5 * b * log_fk)
    z = nu / scale * log_fk
    root = np.sqrt(1 - 2 * rho * z + z * z)
    # Equivalent stable alternatives on opposite tails.
    x = np.where(
        z >= 0,
        np.log((root + z - rho) / (1 - rho)),
        -np.log((root - z + rho) / (1 + rho)),
    )
    ratio = np.divide(z, x, out=np.ones_like(z, dtype=float), where=np.abs(x) > 1e-8)
    ratio = np.where(
        np.abs(z) < 1e-5, 1 - 0.5 * rho * z + (2 - 3 * rho * rho) * z * z / 12, ratio
    )
    l2 = (b * log_fk) ** 2
    correction = (
        b * b * scale * scale / 24
        + rho * beta * nu * scale / 4
        + (2 - 3 * rho * rho) * nu * nu / 24
    )
    return scale * ratio / (1 + l2 / 24 + l2 * l2 / 1920) * (1 + correction * t)


def fit(f, k, t, side, price, beta, level):
    # Least squares in index points, with equal weight per calibration contract.
    def residual(x):
        return (
            (black(f, k, t, hagan(f, k, t, x[0], beta, x[1], x[2]), side) - price)
            / f
            * 10000
        )

    result = least_squares(
        residual,
        [level, -0.45, 2.0],
        bounds=([0.015, -0.985, 0.001], [2, 0.985, 30.0]),
        max_nfev=120,
        ftol=1e-9,
        xtol=1e-9,
        gtol=1e-9,
    )
    if not result.success:
        raise RuntimeError("SABR calibration failed: " + result.message)
    return result.x


def predict(f, k, t, side, beta, params, bump_scale=1.0):
    a, rho, nu = params

    def price(newf, newa):
        local_a = newa * (newf / f) ** (beta - 1)
        return black(newf, k, t, hagan(newf, k, t, local_a, beta, rho, nu), side)

    price0 = price(f, a)
    eps_f = f * 1e-5 * bump_scale
    eps_a = a * 1e-4 * bump_scale
    delta = (price(f + eps_f, a) - price(f - eps_f, a)) / (2 * eps_f)
    da = (price(f, a + eps_a) - price(f, a - eps_a)) / (2 * eps_a)
    return price0, delta, delta + da * rho * nu / f
