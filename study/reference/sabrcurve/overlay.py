"""Convex, normalized call curves with local corrections to two structural priors."""

from dataclasses import dataclass

import numpy as np
from scipy.special import ndtr


@dataclass
class CallBook:
    strikes: np.ndarray
    calls: dict

    def quote(self, forward, strike, days, side):
        f, k, t, c = np.broadcast_arrays(forward, strike, days, side)
        if (
            np.any(~np.isfinite(f + k + t + c))
            or np.any(f <= 0)
            or np.any(k < 0)
            or not np.isin(c, [-1, 1]).all()
        ):
            raise ValueError(
                "Expected positive forwards, nonnegative strikes and side +/-1"
            )
        result = np.empty(f.shape)
        for maturity in np.unique(t):
            if maturity not in self.calls:
                raise ValueError(f"No calibrated expiry at {maturity} days")
            group = t == maturity
            call = np.interp(k[group] / f[group], self.strikes, self.calls[maturity])
            result[group] = f[group] * call - (c[group] == -1) * (f[group] - k[group])
        return result


def convex_curve(x, prices):
    """Lower convex envelope, pinned to (0,1) and a zero right tail."""
    y = np.clip(prices, np.maximum(1 - x, 0), 1)
    keep = []
    for j in range(len(x)):
        while len(keep) >= 2:
            a, b = keep[-2], keep[-1]
            if (y[b] - y[a]) * (x[j] - x[b]) < (y[j] - y[b]) * (x[b] - x[a]):
                break
            keep.pop()
        keep.append(j)
    return np.interp(x, x[keep], y[keep])


def book(day, sabr_price, rough_price, bandwidth, local_weight, rough_weight=0.15):
    """Calibrate on unreserved strikes. Target strike coordinates carry no premiums."""
    k = day.k / day.f
    grid = np.unique(np.r_[0.0, k, 2 * max(1.0, k.max())])
    curves = {}
    previous = np.maximum(1 - grid, 0.0)
    prior = (1 - rough_weight) * sabr_price + rough_weight * rough_price
    for t in np.unique(day.t):
        group = day.t == t
        x, c = k[group], day.c[group]
        index = np.argsort(x)
        x, c = x[index], c[index]
        p0 = (prior[group] / day.f[group])[index]
        train = (~day.held[group])[index]
        # Only training residuals enter the interpolation or extrapolation.
        xt = x[train]
        residual = day.p[group][index][train] / day.f[group][index][train] - p0[train]
        n = min(int(bandwidth), len(xt))
        if n <= 2:
            shift = np.interp(x, xt, residual)
        else:
            shift = np.empty(len(x))
            for j, target in enumerate(x):
                idx = np.argsort(abs(xt - target), kind="stable")[:n]
                dx = xt[idx] - target
                radius = max(abs(dx).max(), 1e-7) * 1.1
                weight = (1 - (abs(dx) / radius) ** 3) ** 3
                shift[j] = np.polynomial.polynomial.polyfit(
                    dx / radius, residual[idx], 1, w=np.sqrt(weight)
                )[0]
        # Decay remote extrapolated residuals towards the structural prior.
        gap = np.maximum(xt[0] - x, np.maximum(x - xt[-1], 0))
        shift *= np.exp(-gap / max(np.median(np.diff(xt)) * 2, 1e-6))
        call = p0 + local_weight * shift + (c == -1) * (1 - x)
        knots = np.r_[0.0, x, grid[-1]]
        envelope = convex_curve(knots, np.r_[1.0, call, 0.0])
        current = np.maximum(previous, np.interp(grid, knots, envelope))
        curves[int(t)] = current
        previous = current
    return CallBook(grid, curves)


def state_features(day, price, previous_closes, native_delta, slopes=None):
    """Design in hedge-ratio units; every observation is available at hedge inception."""
    from .benchmark import iv

    vol = np.maximum(
        0.02, np.nan_to_num(iv(day.f, day.k, day.t / 365, price, day.c), nan=0.3)
    )
    vol = np.clip(vol, 0.04, 1.75)
    time = day.t / 365.0
    w = vol * np.sqrt(time)
    z = np.log(day.f / day.k) / w + 0.5 * w
    delta = ndtr(z) - (day.c == -1)
    gamma = np.exp(-0.5 * np.minimum(z * z, 50))
    atm = np.array([day.levels[t] for t in day.t])
    front = day.front if np.isfinite(day.front) else np.median(day.f)
    history = np.array(
        [*[v for v in previous_closes[-19:] if np.isfinite(v) and v > 0], front]
    )
    ret = np.diff(np.log(history))

    def past(n):
        return np.clip(ret[-n:].sum() / 0.05, -4, 4)

    drawdown = np.clip(np.log(history.max() / front) / 0.10, 0, 4)
    rv = np.sqrt(np.mean(ret[-10:] ** 2) * 252) if len(ret) else np.median(atm)
    term = np.log(day.t / 7.0) / 2
    basis = np.clip(np.log(front / day.f) / 0.01, -3, 3)
    # A signed OTM asymmetry uses the fitted smile only.
    slope = np.empty(len(z))
    for ser in np.unique(day.series):
        if slopes is None:
            mask = (day.series == ser) & ~day.held
            x = np.log(day.k[mask] / day.f[mask])
            slope[day.series == ser] = (
                np.clip(np.polyfit(x, day.v[mask], 1)[0], -12, 12) / 3
            )
        else:
            slope[day.series == ser] = slopes[str(ser)]
    features = np.column_stack(
        [
            gamma,
            gamma * np.clip(z, -3, 3),
            gamma * term,
            gamma * np.clip((atm - 0.32) / 0.20, -2, 3),
            gamma * slope,
            gamma * basis,
            gamma * past(1),
            gamma * past(3),
            gamma * drawdown,
            gamma * np.clip((rv - 0.32) / 0.20, -2, 4),
            delta * basis,
            gamma * (native_delta - delta),
        ]
    )
    return delta, features
