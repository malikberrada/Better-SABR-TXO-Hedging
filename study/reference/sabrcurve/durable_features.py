"""Features at the opening and scenario projections for a single TX futures hedge."""

from collections import deque
from dataclasses import dataclass
from datetime import timedelta
import numpy as np
from scipy.special import ndtr
from .benchmark import hagan
from .confirm_model import ClosingState, scenario_hedges
from .endurance import inputs
from .market import iso
from .hedge import FEES

ANCHORS = (
    "bartlett",
    "black",
    "classic",
    "replay",
    "mirror",
    "surface",
    "surface_mirror",
)
TENORS = np.array(ClosingState.tenors, float)
NODES = np.array([-0.04, 0.0, 0.04])


def interpolate_columns(x, xs, ys):
    return np.column_stack([np.interp(x, xs, y) for y in np.asarray(ys).T])


@dataclass
class Quote:
    anchors: np.ndarray
    linear: np.ndarray
    tree: np.ndarray


@dataclass
class Frame:
    date: str
    quotes: Quote
    held: np.ndarray
    side: np.ndarray
    y: np.ndarray
    move: np.ndarray
    fee: np.ndarray


def native_surface(backend, k, side, year, vol, slope, mark, forward, iv_shift):
    contracts = np.ascontiguousarray(
        np.column_stack([k, vol, slope, mark]), dtype=np.float64
    )
    sides = np.ascontiguousarray(side, dtype=np.int32)
    forward = np.ascontiguousarray(forward, dtype=np.float64)
    iv_shift = np.ascontiguousarray(iv_shift, dtype=np.float64)
    n, m = len(k), len(forward)
    out = np.empty((n, 2 * m), dtype=np.float64)
    backend.run(
        "surface",
        [n, m, float(year), contracts, sides, forward, iv_shift, out],
        {7},
        (out.size + 127) // 128,
    )
    return out[:, :m], out[:, m:]


class SurfaceHistory:
    """Completed adjacent-calendar-day changes in the smile and forward basis."""

    def __init__(self):
        self.samples = deque(maxlen=252)
        self.previous = None
        self.close = ClosingState()
        self.last_scenarios = {}

    def observe(self, d, b, params, info):
        state = self.close.update(d, info)
        observed = []
        for name, par in params.items():
            j = np.flatnonzero(d.series == name)[0]
            f, t = d.f[j], d.t[j]
            vol = hagan(f, f * np.exp(NODES), t / 365, par[0], 0.5, par[1], par[2])
            observed.append(
                [float(t), np.log(f / d.front), *np.log(np.clip(vol, 0.035, 1.6))]
            )
        tab = np.array(sorted(observed, key=lambda v: v[0]))
        surface = interpolate_columns(TENORS, tab[:, 0], tab[:, 1:])
        market = info[0] if info is not None else ""
        today = iso(d.date)
        recent = np.zeros_like(surface)
        if self.previous is not None:
            old_date, old_contract, old_tx, old_surface = self.previous
            if old_date + timedelta(days=1) == today and market == old_contract:
                recent = surface - old_surface
                self.samples.append(
                    (np.log(d.front / old_tx), old_surface[1, 2], recent)
                )
        self.previous = (today, market, d.front, surface)
        return state, surface, recent

    def projections(self, d, b, vol, smile_slope, raw, surface, backend):
        self.last_scenarios = {}
        if len(self.samples) < 8:
            return raw.copy(), raw.copy()
        hist = list(self.samples)
        r = np.array([x[0] for x in hist])
        prev = np.array([x[1] for x in hist])
        shifts = np.stack([x[2] for x in hist])
        mult = np.clip(np.exp(surface[1, 2] - prev), 0.4, 2.5)
        r = np.clip(r * mult, -0.14, 0.14)
        weight = np.exp(
            -0.5 * ((surface[1, 2] - prev) / 0.60) ** 2
            + (np.arange(len(r)) - len(r) + 1) / 130
        )
        weight /= weight.sum()
        ans = np.empty((len(d.k), 2))
        for term in np.unique(d.t):
            m = d.t == term
            t1 = max(term - 1, 1)
            k = d.k[m] / d.f[m]
            j = int(np.clip(np.searchsorted(TENORS, t1), 1, len(TENORS) - 1))
            u = np.clip((t1 - TENORS[j - 1]) / (TENORS[j] - TENORS[j - 1]), 0.0, 1.0)
            hist_shift = (1 - u) * shifts[:, j - 1, :] + u * shifts[:, j, :]
            basis = np.clip(hist_shift[:, 0], -0.012, 0.012)
            n = np.log(k) / 0.04
            left = np.clip(-n, 0.0, 1.0)
            right = np.clip(n, 0.0, 1.0)
            load = np.stack((left, 1 - left - right, right), axis=1)
            ivchange = np.clip(load @ hist_shift[:, 1:].T, -0.55, 0.55)
            now = b[m, 0] / d.f[m]
            nums = []
            dens = []
            steps = []
            marks = native_surface(
                backend,
                k,
                d.c[m],
                max(term - 1, 0) / 365.0,
                vol[m],
                smile_slope[m],
                now,
                r + basis,
                ivchange,
            )
            for s, mark in zip((1, -1), marks):
                # Changes and positions are expressed in units of the target forward.
                step = np.expm1(s * r)[None, :] * d.front / d.f[m, None]
                steps.append(step[0])
                nums.append(np.sum(mark * step * weight, axis=1))
                dens.append(np.sum(step * step * weight, axis=1))
            if getattr(self, "collect_pairs", False):
                self.last_scenarios[int(term)] = (
                    np.flatnonzero(m),
                    np.concatenate(marks, axis=1),
                    np.concatenate(steps),
                    np.tile(weight * 0.5, 2),
                )
            ans[m, 0] = nums[0] / np.maximum(dens[0], 1e-10)
            ans[m, 1] = (nums[0] + nums[1]) / np.maximum(dens[0] + dens[1], 1e-10)
        return tuple(np.clip(ans[:, i], -1.5, 1.5) for i in range(2))


def opening(d, b, params, info, hist, backend):
    state, surface, last = hist.observe(d, b, params, info)
    delta, x = inputs(d, b, params, state, info)
    t = d.t / 365.0
    atm = np.array([d.levels[int(v)] for v in d.t])
    v = np.empty(len(d.k))
    slope = np.empty_like(v)
    for name, par in params.items():
        m = d.series == name
        f = d.f[m]
        k = d.k[m]

        def vola(strike):
            return hagan(f, strike, t[m], par[0], 0.5, par[1], par[2])

        v[m] = np.clip(vola(k), 0.035, 1.65)
        slope[m] = np.clip(
            (vola(k * np.exp(0.001)) - vola(k * np.exp(-0.001))) / 0.002, -6, 6
        )
    z = np.log(d.f / d.k) / (v * np.sqrt(t)) + 0.5 * v * np.sqrt(t)
    g = np.exp(-0.5 * np.minimum(z * z, 60))
    vega = g * np.sqrt(t) / np.sqrt(2 * np.pi)
    asymmetric, mirror = scenario_hedges(d, b, state, v, delta, atm, vega, backend)
    joint, jmirror = hist.projections(d, b, v, slope, delta, surface, backend)
    anchors = np.column_stack(
        [b[:, 2], delta, b[:, 1], asymmetric, mirror, joint, jmirror]
    )
    dc = ndtr(z)
    l = np.clip(np.log(d.t / 9), -3, 2)
    rv = np.clip(state["rv"] / atm, 0.0, 3.0) - 1.0
    atmove = np.clip(interpolate_columns(d.t, TENORS, last)[:, 2], -0.5, 0.5)
    basis = np.clip(interpolate_columns(d.t, TENORS, surface)[:, 0] * 200, -3.0, 3.0)
    dbasis = np.clip(interpolate_columns(d.t, TENORS, last)[:, 0] * 200, -3.0, 3.0)
    oc, highlow, night, _, spread = state["session"]
    day = iso(d.date)
    pos = np.clip(oc / max(highlow, 0.002), -1.0, 1.0)
    shape = (dc - 0.5) * 2
    bends = np.column_stack(
        [g * np.exp(-0.5 * ((z - z0) / 0.7) ** 2) for z0 in (-2, -1, 1, 2)]
    )
    # Smooth strike effects and finite-horizon corrections share information across calls and puts.
    added = np.column_stack(
        [
            bends,
            g * l * rv,
            g * shape * l,
            g * shape * rv,
            g * rv,
            g * atmove * 3,
            g * atmove * shape * 3,
            g * basis,
            g * dbasis,
            g * pos,
            g * d.c * pos,
            g * (day.weekday() == 1),
            g * (day.weekday() == 2),
            g * slope * 0.5,
            g * slope * shape * 0.5,
            g * shape**3,
            g * np.maximum(-state["r1"] / 0.02, 0.0),
            g * (d.t <= 3) * shape,
            g * np.clip((state["curve"][0] - state["curve"][-1]) / 0.1, -3, 3) * shape,
        ]
    )
    deficits = np.clip(anchors[:, [0, 2, 3, 4, 5, 6]] - delta[:, None], -0.85, 0.85)
    linear = np.column_stack([deficits, x[:, 2:], added])
    tree = np.column_stack(
        [
            anchors,
            z,
            np.log(d.t),
            v,
            atm,
            slope,
            rv,
            atmove,
            basis,
            dbasis,
            d.c,
            g,
            dc,
            np.full(len(v), pos),
            np.full(len(v), day.weekday()),
            linear,
        ]
    )
    return Quote(anchors, linear, tree)


def frame(d, quotes):
    return Frame(
        d.date,
        quotes,
        d.held.copy(),
        d.c.copy(),
        1e4 * d.change / d.f,
        1e4 * d.future_move / d.f,
        FEES * d.front / d.f,
    )


def transform(panel, progress, backend, refine=False, flow=None):
    from .durable_flow import add_flow
    from .confirm_eval import bump_predictions

    hist = SurfaceHistory()
    out = []
    with progress.stage(
        "TXO | revalorisation des chocs passés et variables à la clôture", len(panel)
    ) as up:
        for i, (d, b, par, info) in enumerate(panel, 1):
            if refine:
                b = (
                    4 * bump_predictions(d, par, 0.25) - bump_predictions(d, par, 0.5)
                ) / 3.0
            quote = opening(d, b, par, info, hist, backend)
            if flow is not None:
                quote = add_flow(d, b, info, quote, flow.day(d.date))
            out.append(frame(d, quote))
            up(i, d.date)
    return out
