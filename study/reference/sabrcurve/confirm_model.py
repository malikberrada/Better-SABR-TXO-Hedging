"""One-day minimum-variance hedge estimated from historical, non-reserved TXO contracts."""

from collections import deque
from itertools import product

import numpy as np
from scipy.special import ndtr

from .benchmark import black as black_price
from .benchmark import hagan
from .hedge import FEES


def limit(x, low=-3.0, high=3.0):
    return np.clip(x, low, high)


def vol_curve(levels, tenors):
    keys = sorted(levels)
    return np.interp(tenors, keys, [levels[k] for k in keys])


class ClosingState:
    """Observable returns and the non-reserved ATM curve up to the hedge opening."""

    tenors = (3, 7, 14, 30, 45)

    def __init__(self):
        self.previous = None
        self.samples = deque(maxlen=252)

    def update(self, day, info):
        if info is None:
            front_id, reg, night, second = (
                None,
                np.full(6, np.nan),
                np.full(6, np.nan),
                np.nan,
            )
        else:
            front_id, reg, night, second = info
        front = float(day.front)
        curve = vol_curve(day.levels, self.tenors)
        if self.previous is not None:
            prev_id, prev_f, prev_vol = self.previous
            if front_id == prev_id and min(front, prev_f) > 0:
                self.samples.append(
                    np.r_[np.log(front / prev_f), curve - prev_vol, prev_vol]
                )
        self.previous = front_id, front, curve.copy()
        h = np.array(self.samples) if self.samples else np.zeros((1, 11))
        r = h[:, 0]

        def moments(n):
            past = h[-n:]
            returns = past[:, 0]
            denom = returns @ returns
            # Prior variance of two 1%-return observations prevents tiny denominators.
            return (returns @ past[:, 1:6] - 0.0004) / (denom + 0.0002), np.sum(
                returns**3
            ) / (denom + 0.0002)

        leverage, skew = moments(30)
        slow, _ = moments(90)
        rvol = np.sqrt(np.mean(r[-20:] ** 2) * 252)
        ca = np.r_[0.0, np.cumsum(r[-20:])]
        dd = np.max(ca) - ca[-1]

        def logratio(x, y):
            return float(np.log(x / y)) if min(x, y) > 0 and np.isfinite(x + y) else 0.0

        session = np.array(
            [
                logratio(reg[3], reg[0]),
                logratio(reg[1], reg[2]),
                logratio(night[3], night[0]),
                logratio(night[1], night[2]),
                logratio(second, front),
            ]
        )
        return dict(
            curve=curve,
            lev=leverage,
            slow=slow,
            skew=skew,
            rv=rvol,
            drawdown=dd,
            r1=r[-1],
            r3=r[-3:].sum(),
            r10=r[-10:].sum(),
            session=session,
            shocks=h,
        )


def hedge_basis(day, baseline, params, state, backend=None, scenarios=True):
    """All strike inputs come from SABR trained on calibration strikes."""
    t = day.t / 365.0
    atm = np.array([day.levels[k] for k in day.t])
    vol = np.empty(len(t))
    for name, par in params.items():
        m = day.series == name
        vol[m] = hagan(day.f[m], day.k[m], t[m], par[0], 0.5, par[1], par[2])
    vol = limit(vol, 0.03, 1.75)
    w = vol * np.sqrt(t)
    z = np.log(day.f / day.k) / w + w * 0.5
    black = ndtr(z) - (day.c == -1)
    g = np.exp(-0.5 * np.minimum(z * z, 70.0))
    vega = g * np.sqrt(t) / np.sqrt(2 * np.pi)
    term = np.log(day.t / 7.0) / 2
    basis = limit(np.log(day.front / day.f) / 0.01)
    av = limit((atm - 0.25) / 0.16, -1.5, 4.0)
    lev = limit(np.interp(day.t, ClosingState.tenors, state["lev"]), -16, 12)
    slow = limit(np.interp(day.t, ClosingState.tenors, state["slow"]), -16, 12)
    gammastep = g / np.sqrt(2 * np.pi) / w * limit(state["skew"], -0.08, 0.08) * 0.5
    intra, session_range, overnight, night_range, spread = state["session"]

    def s(value):
        return limit(value / 0.02)

    bslope = baseline[:, 2] - black
    cslope = baseline[:, 1] - black
    level7, level30 = state["curve"][[1, 3]]
    rv = limit((state["rv"] - 0.23) / 0.17, -1.5, 4.0)
    draw = limit(state["drawdown"] / 0.07, 0.0, 4.0)
    x = [
        g,
        g * limit(z),
        g * term,
        g * av,
        bslope,
        cslope,
        vega * lev,
        g * basis,
        black * basis,
        g * s(state["r1"]),
        g * s(state["r3"]),
        g * draw,
        g * rv,
        g * s(intra),
        g * s(overnight),
        g * s(session_range - 0.012),
        g * s(night_range - 0.012),
        g * limit((level7 - level30) / 0.12),
        g * limit((level30 - state["rv"]) / 0.15),
        g * limit(spread / 0.01),
        limit(gammastep, -0.4, 0.4),
        vega * slow,
        g * term * av,
        g * av * limit(z),
        g * term * limit(z),
        g * np.maximum(av, 0.0),
        g * s(state["r1"]) * av,
        g * s(intra) * av,
        g * s(overnight) * av,
        bslope * av,
        bslope * term,
        g * (z * z / (1 + z * z)),
        black,
        g * s(state["r10"]),
    ]
    hist_hedge, symmetric = (
        scenario_hedges(day, baseline, state, vol, black, atm, vega, backend)
        if scenarios
        else (black, black)
    )
    x.extend(
        (
            hist_hedge - black,
            symmetric - black,
            (hist_hedge - symmetric) * av,
            (symmetric - black) * term,
            g / (1 + day.t),
            g * day.c / (1 + day.t),
        )
    )
    return black, np.column_stack(x)


FEATURES = (
    "atm",
    "moneyness",
    "expiry",
    "vol_level",
    "bartlett_minus_black",
    "sabr_minus_black",
    "recent_leverage",
    "basis",
    "delta_basis",
    "return_1",
    "return_3",
    "drawdown",
    "realized_vol",
    "regular_return",
    "night_return",
    "regular_range",
    "night_range",
    "vol_term",
    "iv_minus_realized",
    "futures_spread",
    "gamma_asymmetry",
    "slow_leverage",
    "term_vol",
    "moneyness_vol",
    "term_moneyness",
    "excess_vol",
    "return_vol",
    "regular_return_vol",
    "night_return_vol",
    "bartlett_vol",
    "bartlett_term",
    "smile_wing",
    "black",
    "return_10",
    "historical_reprice",
    "symmetric_reprice",
    "reprice_asymmetry_vol",
    "reprice_term",
    "expiry_curvature",
    "expiry_side",
)

GROUPS = {
    "level": (0, 1, 2, 3),
    "smile": (0, 1, 2, 3, 4, 5, 6, 17, 20, 21),
    "term": (
        0,
        1,
        2,
        3,
        4,
        5,
        6,
        7,
        8,
        17,
        18,
        19,
        20,
        21,
        22,
        23,
        24,
        25,
        29,
        30,
        31,
        32,
    ),
    "returns": (
        0,
        1,
        2,
        3,
        4,
        5,
        6,
        7,
        8,
        9,
        10,
        11,
        12,
        17,
        18,
        20,
        21,
        22,
        23,
        24,
        25,
        29,
        30,
        31,
        32,
        33,
    ),
    "session": tuple(range(34)),
    "scenarios": (0, 1, 2, 3, 4, 5, 6, 17, 20, 21, 34, 35, 36, 37, 38, 39),
    "full": tuple(range(len(FEATURES))),
}


def pnl_error(day, ratio, mask):
    return (day.change[mask] - ratio * day.future_move) / day.f[
        mask
    ] * 1e4 - FEES * np.abs(ratio) * day.front / day.f[mask]


def moments_for_day(day, black, x, mask):
    if not mask.any():
        return None
    scale = 1e4 / day.f[mask]
    dx = scale * day.future_move + day.c[mask] * FEES * day.front / day.f[mask]
    y = scale * day.change[mask]
    residual = y - black[mask] * dx
    a = np.column_stack([x[mask] * dx[:, None], residual])
    return a.T @ a


def solve_moments(gram, cols, prior, ridge):
    # Each feature represents a dimensionless change in the hedge ratio.
    idx = np.array(cols)
    xx = gram[np.ix_(idx, idx)]
    # Use scale-normalized ridge, with a floor for barely identifiable terms.
    penalty = np.maximum(xx.diagonal(), 100.0) * ridge
    target = gram[idx, -1] - gram[idx, :-1] @ prior
    betas = prior.copy()
    betas[idx] += np.linalg.solve(xx + np.diag(penalty), target)
    return betas


def horizon_hedge(side, black, x, coefficients, backend=None):
    if backend is not None:
        out = np.empty(len(black), dtype=np.float64)
        args = [
            len(black),
            x.shape[1],
            np.ascontiguousarray(side, np.int32),
            np.ascontiguousarray(black, np.float64),
            np.ascontiguousarray(x, np.float64),
            np.ascontiguousarray(coefficients, np.float64),
            out,
        ]
        backend.run("project", args, {6}, (len(out) + 127) // 128)
        return out
    h = black + x @ np.asarray(coefficients)
    return np.clip(h, -(side == -1).astype(float), (side == 1).astype(float))


def design_day(day, baseline, pars, info, history, backend=None):
    state = history.update(day, info)
    black, x = hedge_basis(day, baseline, pars, state, backend)
    m = np.isfinite(day.change + day.future_move)
    tr = m & ~day.held
    return dict(
        date=day.date,
        n_train=int(tr.sum()),
        gram=moments_for_day(day, black, x, tr),
        move_bp=float(abs(day.future_move / day.front) * 1e4),
        black=black,
        x=x,
        regime=regime_state(state),
    )


def candidates():
    for g, weight, ridge, prior in product(
        GROUPS,
        ("option", "session", "robust"),
        (0.003, 0.025, 0.12, 0.5, 2.0),
        (0.0, 0.5, 1.0),
    ):
        yield dict(group=g, weight=weight, ridge=ridge, prior=prior)


def regime_state(state):
    short, long = state["curve"][[1, 3]]
    scaled = max(short / np.sqrt(252), 0.007)
    return np.array(
        [
            np.log(max(0.05, short)),
            np.log(max(0.05, long)),
            (short - long) / max(0.1, long),
            state["r1"] / scaled,
            state["session"][0] / scaled,
            state["drawdown"] / 0.08,
            np.log(max(0.05, state["rv"])),
        ]
    )


def memberships(regime, grid):
    regime = np.atleast_2d(regime)
    level = 0.65 * regime[:, 0] + 0.35 * regime[:, 1]
    anchors = np.log([0.12, 0.21, 0.34, 0.6])
    log_weight = -0.5 * ((level[:, None] - anchors) / 0.34) ** 2
    if grid != "vol":
        j, scale, centers = {
            "trend": (3, 1.0, (-1.2, 0.0, 1.2)),
            "intraday": (4, 0.8, (-1.0, 0.0, 1.0)),
            "term": (2, 0.14, (-0.15, 0.0, 0.22)),
        }[grid]
        extra = -0.5 * ((regime[:, j, None] - np.array(centers)) / scale) ** 2
        log_weight = (log_weight[:, :, None] + extra[:, None, :]).reshape(
            len(regime), -1
        )
    weights = np.exp(log_weight - log_weight.max(axis=1, keepdims=True))
    return weights / weights.sum(axis=1, keepdims=True)


def hedge_coefficients(model, state):
    if model.get("kind", "linear") == "linear":
        return np.asarray(model["coefficients"])
    weights = memberships(regime_state(state), model["rule"]["grid"])[0]
    return weights @ np.asarray(model["experts"])


def scenario_hedges(day, baseline, state, sigma, delta, atm, vega, backend=None):
    """Reprice the one-day horizon under joint, observable historical return/IV moves."""
    past = state["shocks"]
    if len(past) < 8:
        return delta.copy(), delta.copy()
    short = state["curve"][1]
    past_short = np.clip(past[:, 7], 0.06, 1.25)
    multiplier = np.clip(short / past_short, 0.4, 2.5)
    returns = np.clip(past[:, 0] * multiplier, -0.12, 0.12)
    distance = np.log(max(0.06, short) / past_short)
    weights = np.exp(-0.5 * (distance / 0.60) ** 2) * np.exp(
        (np.arange(len(past)) - len(past) + 1) / 170.0
    )
    weights /= weights.sum()
    future_days = np.maximum(day.t - 1, 0)
    now = baseline[:, 0] / day.f
    # Vega is expressed per unit of forward. The derivative of the fitted smile
    # is clipped in low-vega tails where its ratio is numerically ill-conditioned.
    slide = np.clip((baseline[:, 1] - delta) / np.maximum(vega, 0.0001), -15.0, 15.0)
    dvol = np.empty((len(day.t), len(past)))
    for t in np.unique(day.t):
        tenor = max(t - 1, 1)
        keys = ClosingState.tenors
        j = int(np.clip(np.searchsorted(keys, tenor, side="right"), 1, len(keys) - 1))
        i = max(0, j - 1)
        mix = np.clip((tenor - keys[i]) / (keys[j] - keys[i]), 0.0, 1.0)
        dv = (1 - mix) * past[:, i + 1] + mix * past[:, j + 1]
        dvol[day.t == t] = np.clip(dv * multiplier, -0.35, 0.35)
    sigma_roll = vol_curve(day.levels, np.maximum(future_days, 1)) - atm
    if backend is not None:
        options = np.column_stack(
            [day.k / day.f, future_days / 365.0, sigma + sigma_roll, slide, now]
        )
        dx_up, dx_down = np.expm1(returns), np.expm1(-returns)
        shocks = np.column_stack(
            [
                returns,
                np.exp(returns),
                np.exp(-returns),
                dx_up * weights,
                dx_down * weights,
            ]
        )
        denom = np.array([weights @ (dx_up * dx_up), weights @ (dx_down * dx_down)])
        out = np.empty((len(day.t), 2))
        args = [
            len(out),
            len(past),
            options,
            np.ascontiguousarray(day.c, np.int32),
            shocks,
            dvol,
            denom,
            out,
        ]
        backend.run("scenario", args, {7}, len(out))
        return out[:, 0], out[:, 1]

    def cross(sign):
        r = sign * returns
        dx = np.expm1(r)
        nextvol = np.clip(
            (sigma + sigma_roll)[:, None] + sign * dvol + slide[:, None] * r, 0.02, 2.3
        )
        # A zero time to expiry is priced exactly as intrinsic.
        value = black_price(
            np.exp(r)[None, :],
            (day.k / day.f)[:, None],
            future_days[:, None] / 365,
            nextvol,
            day.c[:, None],
        )
        num = (value - now[:, None]) @ (dx * weights)
        den = weights @ (dx * dx)
        return num, den

    positive, upden = cross(1.0)
    negative, downden = cross(-1.0)
    return np.clip(positive / max(upden, 1e-12), -1.3, 1.3), np.clip(
        (positive + negative) / max(upden + downden, 1e-12), -1.3, 1.3
    )
