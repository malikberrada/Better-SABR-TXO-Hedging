"""Conditional Gaussian cubature of a tempered rough forward-variance model."""

from dataclasses import dataclass
from threading import RLock
import numpy as np
from scipy.special import gammainc, gamma, ndtri, ndtr
from scipy.stats import qmc
from .backend import select


def readonly(a):
    a.setflags(write=False)
    return a


@dataclass(frozen=True)
class Shape:
    hurst: float = 0.16
    damping: float = 8.0
    volvol: float = 1.6
    rho: float = -0.65

    def check(self):
        if not (
            0 < self.hurst <= 0.5
            and 0 <= self.damping <= 1000
            and 0 <= self.volvol <= 10
            and -1 < self.rho < 1
        ):
            raise ValueError(
                "Require 0<H<=0.5, 0<=damping<=1000, 0<=volvol<=10, |rho|<1"
            )


def integral(power, rate, x):
    if rate == 0:
        return x**power / power
    return gamma(power) * gammainc(power, rate * x) / rate**power


class Engine:
    """One valuation origin, a common regular ACT/365 grid and scrambled Sobol paths."""

    def __init__(self, days=45, paths=1024, substeps=1, seed=1729, backend="auto"):
        if (
            not all(isinstance(i, (int, np.integer)) for i in (days, paths, substeps))
            or min(days, substeps) < 1
            or paths < 16
            or paths & (paths - 1)
        ):
            raise ValueError(
                "days and substeps must be positive integers; paths must be a power of two >=16"
            )
        days, paths, substeps = int(days), int(paths), int(substeps)
        self.steps = days * substeps
        if self.steps * 2 > 21201 or self.steps * paths >= 2**31:
            raise ValueError("Grid exceeds Sobol/native array limits")
        self.days, self.paths, self.substeps = days, paths, substeps
        self.dt = 1 / (365 * substeps)
        self.time = np.arange(self.steps) * self.dt
        self.backend = select(backend)
        points = qmc.Sobol(self.steps * 2, scramble=True, seed=seed).random_base2(
            paths.bit_length() - 2
        )
        gaussian = ndtri(
            np.clip(points, np.finfo(float).eps, 1 - np.finfo(float).eps)
        ).T
        both = np.ascontiguousarray(np.concatenate((gaussian, -gaussian), axis=1))
        self.z, self.u = readonly(both[::2].copy()), readonly(both[1::2].copy())
        self._surface_lock = RLock()
        self.key = self.factors = None
        self.fft_threshold = 192

    def close(self):
        self.backend.close()

    def __enter__(self):
        return self

    def __exit__(self, *unused):
        self.close()

    def surface(
        self,
        shape=Shape(),
        spot_vol=0.2,
        long_vol=0.2,
        kappa=12.0,
        mode="log",
        forward_variance=None,
    ):
        with self._surface_lock:
            return self._surface(
                shape, spot_vol, long_vol, kappa, mode, forward_variance
            )

    def _surface(self, shape, spot_vol, long_vol, kappa, mode, forward_variance):
        shape.check()
        if (
            mode not in ("normal", "log")
            or not np.isfinite([spot_vol, long_vol, kappa]).all()
            or min(spot_vol, long_vol) <= 0
            or kappa < 0
        ):
            raise ValueError(
                "Expected positive volatilities, positive or zero kappa and normal or log mode"
            )
        key = (shape.hurst, shape.damping, shape.volvol)
        if key != self.key:
            h, lam, eta = key
            x = np.arange(self.steps + 1) * self.dt
            weights = np.diff(integral(h + 0.5, lam, x)) * np.sqrt(2 * h / self.dt)
            extra = max(
                0.0, 2 * h * integral(2 * h, 2 * lam, self.dt) - weights[0] ** 2
            )
            variance = np.r_[0, np.cumsum(weights[:-1] ** 2) + extra]
            sd = eta * np.sqrt(variance)
            safe_sd = np.where(sd > 0, sd, 1.0)
            cap = 12.0
            a = np.log(cap) / safe_sd
            norm = np.where(sd > 0, ndtr(a - 0.5 * sd) + cap * ndtr(-a - 0.5 * sd), 1.0)
            factors = np.empty_like(self.z)
            size = 1 << (2 * self.steps - 2).bit_length()
            if self.steps >= self.fft_threshold and size <= 2048:
                indices = np.arange(size, dtype=np.int32)
                rev = np.zeros(size, dtype=np.int32)
                for bit in range(size.bit_length() - 1):
                    rev = 2 * rev + ((indices >> bit) & 1)
                tw = np.exp(-2j * np.pi * np.arange(size // 2) / size)
                transform = np.fft.fft(weights, n=size)
                args = [
                    self.paths,
                    self.steps,
                    size,
                    self.z,
                    self.u,
                    rev,
                    tw.real.copy(),
                    tw.imag.copy(),
                    transform.real.copy(),
                    transform.imag.copy(),
                    variance,
                    norm,
                    np.sqrt(extra),
                    eta,
                    factors,
                ]
                self.backend.run("fft", args, {14}, self.paths)
            else:
                self.backend.run(
                    "factor",
                    [
                        self.paths,
                        self.steps,
                        self.z,
                        self.u,
                        weights,
                        variance,
                        np.sqrt(extra),
                        eta,
                        norm,
                        factors,
                    ],
                    {9},
                    (factors.size + 127) // 128,
                )
            self.key, self.factors = key, readonly(factors)
        curve = (
            long_vol**2 + (spot_vol**2 - long_vol**2) * np.exp(-kappa * self.time)
            if forward_variance is None
            else np.array(forward_variance, dtype="d", copy=True)
        )
        if (
            curve.shape != (self.steps,)
            or not np.isfinite(curve).all()
            or np.any(curve <= 0)
        ):
            raise ValueError(
                "forward_variance must contain one finite positive value per integration step"
            )
        mean = np.empty_like(self.z)
        var = np.empty_like(self.z)
        self.backend.run(
            "moment",
            [
                self.paths,
                self.steps,
                int(mode == "log"),
                self.dt,
                shape.rho,
                self.z,
                self.factors,
                curve,
                mean,
                var,
            ],
            {8, 9},
            (self.paths + 127) // 128,
        )
        center = mean.mean(axis=1, keepdims=True)
        if mode == "log":
            mean /= center
        else:
            mean -= center
        if (
            not np.isfinite(mean).all()
            or not np.isfinite(var).all()
            or (mode == "log" and np.any(mean <= 0))
        ):
            raise FloatingPointError(
                "Nonfinite sampled moments; reduce the time step or the vol-of-vol range"
            )
        return Surface(self, readonly(mean), readonly(var), mode)


class Surface:
    def __init__(self, engine, means, variances, mode):
        self.engine, self.means, self.variances, self.mode = (
            engine,
            means,
            variances,
            mode,
        )

    def quote(self, forward, strike, days, side=1, hedge_days=1, hedge=True):
        """Return columns [undiscounted price, finite-horizon hedge, frozen-curve delta]."""
        f, k, t, c, h = np.broadcast_arrays(forward, strike, days, side, hedge_days)
        shape = f.shape
        if (
            not all(np.isfinite(x).all() for x in (f, k, t, c, h))
            or not np.isin(c, [-1, 1]).all()
        ):
            raise ValueError("Expected finite inputs and sides +1/-1")
        if self.mode == "log" and (np.any(f <= 0) or np.any(k <= 0)):
            raise ValueError(
                "Positive forwards and strikes required in log mode; signed values use normal mode"
            )
        e = self.engine
        if (
            np.any(t != np.floor(t))
            or np.any(h != np.floor(h))
            or np.any(t < 1)
            or np.any(t > e.days)
            or np.any(h < 1)
            or np.any(h > t)
        ):
            raise ValueError("Require integer days with 1<=hedge_days<=days<=grid")
        f, k, t, c, h = [np.ravel(x) for x in (f, k, t, c, h)]
        norm = np.ascontiguousarray(k / f if self.mode == "log" else k - f, dtype="d")
        rows = np.ascontiguousarray(t * e.substeps - 1, dtype=np.int32)
        hrows = np.ascontiguousarray(h * e.substeps - 1, dtype=np.int32)
        sides = np.ascontiguousarray(c, dtype=np.int32)
        out = np.empty((len(f), 3))
        if len(f):
            e.backend.run(
                "quote",
                [
                    e.paths,
                    len(f),
                    int(self.mode == "log"),
                    int(hedge),
                    self.means,
                    self.variances,
                    rows,
                    hrows,
                    sides,
                    norm,
                    out,
                ],
                {10},
                len(f),
            )
            if self.mode == "log":
                out[:, 0] *= f
        return out.reshape(shape + (3,))


class Mixture:
    """A single latent regime is drawn for the whole path across all maturities."""

    def __init__(self, surfaces, weights):
        self.surfaces = list(surfaces)
        self.weights = np.asarray(weights, dtype=float)
        if (
            not self.surfaces
            or self.weights.shape != (len(self.surfaces),)
            or not np.isfinite(self.weights).all()
            or np.any(self.weights < 0)
            or not np.isclose(self.weights.sum(), 1.0, rtol=0, atol=1e-10)
        ):
            raise ValueError("Expected nonnegative regime weights summing to one")
        first = self.surfaces[0]
        if any(
            s.mode != first.mode
            or s.engine.days != first.engine.days
            or s.engine.substeps != first.engine.substeps
            for s in self.surfaces
        ):
            raise ValueError("Regimes must share forward domain and time grid")

    def quote(self, forward, strike, days, side=1, hedge_days=1):
        values = np.stack(
            [s.quote(forward, strike, days, side, hedge_days) for s in self.surfaces]
        )
        result = np.tensordot(self.weights, values, axes=(0, 0))
        hedges = values[..., 1]
        var = np.stack([hedge_variance(s, hedge_days) for s in self.surfaces])
        var = var.reshape((len(var),) + (1,) * (hedges.ndim - var.ndim) + var.shape[1:])
        result[..., 1] = np.tensordot(
            self.weights, hedges * var, axes=(0, 0)
        ) / np.tensordot(self.weights, var, axes=(0, 0))
        return result


def hedge_variance(surface, days=1):
    idx = np.asarray(days) * surface.engine.substeps - 1
    m, v = surface.means[idx], surface.variances[idx]
    if surface.mode == "log":
        return np.mean((m - 1) ** 2 + m * m * np.expm1(v), axis=-1)
    return np.mean(m * m + v, axis=-1)


def calendar_calls(surface, forward, strikes, days):
    """Convex-order envelope of ALL daily marginals through the last requested day.

    Prices are undiscounted and refer to one common forward. Returns corrected and
    original call grids. In exact arithmetic each corrected slice is convex
    and decreasing in strike, including between supplied grid points when the
    function is re-evaluated there.
    """
    k = np.atleast_1d(np.asarray(strikes, dtype=float))
    d = np.atleast_1d(np.asarray(days))
    if (
        k.ndim != 1
        or d.ndim != 1
        or not d.size
        or not k.size
        or np.any(d < 1)
        or np.any(d != np.floor(d))
    ):
        raise ValueError("Expected a strike vector and positive integer maturities")
    axis = np.arange(1, int(d.max()) + 1)
    if isinstance(surface, Mixture):
        raw = sum(
            w * s.quote(forward, k[None, :], axis[:, None], hedge=False)[..., 0]
            for w, s in zip(surface.weights, surface.surfaces)
        )
    else:
        raw = surface.quote(forward, k[None, :], axis[:, None], hedge=False)[..., 0]
    idx = d.astype(int) - 1
    return np.maximum.accumulate(raw, axis=0)[idx], raw[idx]
