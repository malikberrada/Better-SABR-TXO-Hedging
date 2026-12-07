"""Sequential one-future hedge. Learn only from non-reserved options with matured P&L."""

from itertools import product
import numpy as np
from scipy.special import ndtr
from .benchmark import hagan
from .confirm_model import ClosingState, horizon_hedge
from .confirm_eval import bump_predictions, inference
from .hedge import FEES

FEATURES = (
    "bartlett",
    "classic",
    "atm",
    "delta_shape",
    "delta_square",
    "maturity",
    "vol_level",
    "vega_leverage",
    "observed_smile",
    "iv_term",
    "one_day_return",
    "three_day_return",
    "vol_spread",
    "gamma_asymmetry",
    "futures_basis",
    "vol_tenor",
    "short_expiry",
    "side_short_expiry",
    "return_vol",
    "smile_by_term",
    "gamma_return",
    "futures_close_gap",
    "hedge_scale",
    "stress",
    "vol_moneyness",
    "call_put",
    "side_shape",
    "side_expiry",
    "side_vol",
    "quote_basis",
    "quote_level",
    "spot_interval",
    "atm_spread",
    "vega_skew",
    "term_drift",
    "weekly",
    "implied_shift",
    "secant",
    "secant_asym",
    "side_wing",
)
GROUPS = {
    "hw": (0, 2, 3, 4),
    "smile": (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 13, 14),
    "state": tuple(range(25)),
    "quote": (0, 1, 2, 3, 4, 5, 6, 7, 8, 14, 25, 26, 27, 28, 29, 30, 31, 32, 37, 38),
    "full": tuple(range(len(FEATURES))),
}


def inputs(d, b, params, state, info):
    t = d.t / 365.0
    w = np.empty(len(t))
    local = np.zeros(len(t))
    for ser, par in params.items():
        m = d.series == ser
        cal = m & ~d.held
        w[m] = np.clip(
            hagan(d.f[m], d.k[m], t[m], par[0], 0.5, par[1], par[2]), 0.03, 1.75
        ) * np.sqrt(t[m])
        xx = d.k[cal] / d.f[cal]
        residual = (d.p[cal] - b[cal, 0]) / d.f[cal]
        target = d.k[m] / d.f[m]
        n = min(5, len(xx))
        nn = np.argsort(abs(target[:, None] - xx[None, :]), axis=1, kind="stable")[
            :, :n
        ]
        x = xx[nn]
        x = x - x.mean(axis=1, keepdims=True)
        y = residual[nn]
        slope = np.sum(x * y, axis=1) / np.maximum(np.sum(x * x, axis=1), 1e-10)
        local[m] = np.clip(-target * slope, -0.35, 0.35)
    z = np.log(d.f / d.k) / w + 0.5 * w
    dc = ndtr(z)
    delta = dc - (d.c == -1)
    g = np.exp(-0.5 * np.minimum(z * z, 60.0))
    expiry = np.log(d.t / 7.0) / 2
    atm = np.array([d.levels[int(k)] for k in d.t])
    iv = np.clip((atm - 0.25) / 0.18, -1.5, 4)
    move = np.clip(state["r1"] / 0.02, -3, 3)
    risk = np.clip((atm - state["rv"]) / 0.18, -3, 3)
    asym = np.clip(g / (np.sqrt(2 * np.pi) * w) * state["skew"] * 0.5, -0.5, 0.5)
    lev = np.clip(np.interp(d.t, ClosingState.tenors, state["lev"]), -15, 12)
    basis = np.clip(np.log(d.front / d.f) / 0.01, -3, 3)
    gap = 0.0
    if info is not None:
        reg = info[1]
        if min(reg[3], reg[5]) > 0:
            gap = np.clip(np.log(reg[3] / reg[5]) / 0.002, -3, 3)
    x = np.column_stack(
        [
            b[:, 2] - delta,
            b[:, 1] - delta,
            g,
            g * (dc - 0.5) * 2,
            g * ((dc - 0.5) * 2) ** 2,
            g * expiry,
            g * iv,
            g * np.sqrt(t) * lev / np.sqrt(2 * np.pi),
            local,
            g * np.clip((state["curve"][1] - state["curve"][3]) / 0.10, -3, 3),
            g * move,
            g * np.clip(state["r3"] / 0.035, -3, 3),
            g * risk,
            asym,
            g * basis,
            g * iv * expiry,
            g / (1 + d.t),
            g * d.c / (1 + d.t),
            g * move * iv,
            (b[:, 2] - delta) * expiry,
            g / w / 60 * move,
            g * gap,
            delta,
            g * np.maximum(iv, 0),
            g * iv * (dc - 0.5) * 2,
        ]
    )
    # Differences between unreserved two-sided quotes and current settlements.
    # Wide or absent quotes get zero weight. No target-contract quote is read.
    quote_basis = np.zeros(len(t))
    quote_value = np.zeros(len(t))
    spread = np.zeros(len(t))
    for ser in params:
        m = d.series == ser
        cal = m & ~d.held & np.isfinite(d.bid + d.ask) & (d.ask >= d.bid) & (d.bid > 0)
        if not cal.any():
            continue
        train_f = d.f[cal]
        daily = np.maximum(0.005, atm[cal] / np.sqrt(252))
        width = (d.ask[cal] - d.bid[cal]) / train_f / daily
        dif = np.clip(
            ((d.ask[cal] + d.bid[cal]) * 0.5 - d.p[cal]) / train_f / daily, -0.3, 0.3
        )
        zcal = z[cal]
        for sideval in (-1, 1):
            sel = d.c[cal] == sideval
            if not sel.any():
                continue
            target = m & (d.c == sideval)
            weights = np.exp(-0.5 * ((z[target, None] - zcal[sel]) / 0.60) ** 2) / (
                1 + (width[sel] / 0.05) ** 2
            )
            quote_value[target] = (weights @ dif[sel]) / (1.0 + weights.sum(axis=1))
            spread[target] = (weights @ np.minimum(width[sel], 0.4)) / (
                1.0 + weights.sum(axis=1)
            )
        quote_basis[m] = np.average(
            dif * d.c[cal], weights=1.0 / (1.0 + (width / 0.05) ** 2)
        )
    # Reprice a standardized positive and negative move through the next closing.
    # In the tails, the secant differs from the infinitesimal SABR derivative.
    from .benchmark import black

    step = np.clip(atm / np.sqrt(252), 0.004, 0.065)
    slide = np.clip(np.interp(d.t, ClosingState.tenors, state["lev"]), -12.0, 8.0)
    tnext = np.maximum(t - 1.0 / 365.0, 0.0)
    vol = w / np.sqrt(t)
    intrinsic0 = b[:, 0] / d.f

    def disp(sign):
        ret = sign * step
        nf = np.exp(ret)
        return (
            black(nf, d.k / d.f, tnext, np.clip(vol + slide * ret, 0.025, 1.75), d.c)
            - intrinsic0
        ) / np.expm1(ret)

    hu, hd = disp(1.0), disp(-1.0)
    secant = 0.5 * (hu + hd) - delta
    range_daily = state["session"][1]
    more = np.column_stack(
        [
            g * d.c,
            g * (dc - 0.5) * d.c,
            g * expiry * d.c,
            g * iv * d.c,
            g * quote_basis * 5,
            quote_value * 5,
            g * np.clip(range_daily / 0.018, 0, 4),
            g * spread * 5,
            g * iv * lev / 7,
            g * move * expiry,
            g * (d.t <= 7),
            g * np.clip((state["curve"][0] - state["curve"][3]) / 0.12, -3, 3),
            np.clip(secant, -0.6, 0.6),
            np.clip((hu - hd) * iv, -0.7, 0.7),
            g * d.c / (1.0 + z * z),
        ]
    )
    return delta, np.column_stack((x, more))


def cross_products(d, delta, x):
    m = ~d.held & np.isfinite(d.change + d.future_move)
    if not m.any():
        return None
    dx = (1e4 * d.future_move + d.c[m] * FEES * d.front) / d.f[m]
    y = 1e4 * d.change[m] / d.f[m] - delta[m] * dx
    design = np.column_stack((dx[:, None] * x[m], y))
    # Equal weight per session. Cap extreme TX moves only in slope estimation.
    return design.T @ design / len(y) / (1 + abs(d.future_move / d.front) * 70.0)


def make_records(panel, progress, refine=False):
    hist = ClosingState()
    out = []
    with progress.stage(
        "TXO | information à la clôture et observations réglées", len(panel)
    ) as up:
        for i, (d, b, params, info) in enumerate(panel):
            st = hist.update(d, info)
            h, x = inputs(d, b, params, st, info)
            valid = np.isfinite(d.change + d.future_move)
            m = d.held & valid
            tr = ~d.held & valid
            record = {
                "date": d.date,
                "stress": float(
                    1
                    / (1 + np.exp(-np.clip((st["curve"][2] - 0.235) / 0.055, -12, 12)))
                ),
                "gram": cross_products(d, h, x),
                "x": x[m],
                "black": h[m],
                "side": d.c[m],
                "bartlett": b[m, 2],
                "classic": b[m, 1],
                "y": d.change[m] * 1e4 / d.f[m],
                "dx": d.future_move * 1e4 / d.f[m],
                "fee": FEES * d.front / d.f[m],
                "fit": (
                    x[tr],
                    h[tr],
                    b[tr, 2],
                    d.c[tr],
                    d.change[tr] * 1e4 / d.f[tr],
                    d.future_move * 1e4 / d.f[tr],
                    FEES * d.front / d.f[tr],
                ),
            }
            if refine and m.any():
                val = (
                    4 * bump_predictions(d, params, 0.25)
                    - bump_predictions(d, params, 0.5)
                ) / 3.0
                hf, xf = inputs(d, val, params, st, info)
                record.update(xf=xf[m], blackf=hf[m], bf=val[m, 2])
            out.append(record)
            up(i + 1, d.date)
    return out


def prefix_moments(records, half, conditional=False):
    # A state-specific bank pools neighboring observations and shrinks sparse
    # high-volatility episodes toward the global equation.
    p = len(FEATURES) + 1
    regimes = 2 if conditional else 1
    bank = np.zeros((len(records), p, p))
    total = np.zeros((regimes, p, p))
    mass = np.zeros(regimes)
    decay = 1.0 if half == 0 else 0.5 ** (1.0 / half)
    for i, r in enumerate(records):
        weights = (
            np.array([1 - r["stress"], r["stress"]]) if conditional else np.ones(1)
        )
        n = mass.sum()
        if n:
            avg = total.sum(axis=0) / n
            smooth = 0.06 * n
            empirical = (total + smooth * avg) / (mass[:, None, None] + smooth)
            bank[i] = np.tensordot(weights, empirical, axes=1)
        total *= decay
        mass *= decay
        if r["gram"] is not None:
            total += weights[:, None, None] * r["gram"]
            mass += weights
    return bank


def ratios_for_bank(bank, rule):
    p = len(FEATURES)
    cols = np.array(GROUPS[rule["group"]])
    prior = np.zeros(p)
    prior[0] = rule["prior"]
    xx = bank[:, cols][:, :, cols].copy()
    gram_diag = np.maximum(np.diagonal(xx, axis1=1, axis2=2), 100.0)
    j = np.arange(len(cols))
    xx[:, j, j] += rule["ridge"] * gram_diag
    rhs = bank[:, cols, -1] - bank[:, cols, 0] * rule["prior"]
    sol = np.linalg.solve(xx, rhs[:, :, None])[:, :, 0]
    beta = np.tile(prior, (len(bank), 1))
    beta[:, cols] += sol
    return beta


def trials(records, progress):
    """Forward calendar folds 2010, 2011, 2012, 2013. All prior records seed the bank."""
    cut = "20100101"
    dates = np.array([r["date"] for r in records])
    valid = [i for i, r in enumerate(records) if r["date"] >= cut and len(r["y"])]
    if not valid:
        raise ValueError("No eligible development hedges")
    idx = np.repeat(valid, [len(records[i]["y"]) for i in valid])

    def stack(k):
        return np.concatenate([records[i][k] for i in valid])

    x, raw, side, y, dx, fee = [
        stack(k) for k in ("x", "black", "side", "y", "dx", "fee")
    ]
    ref = (y - stack("bartlett") * dx - abs(stack("bartlett")) * fee) ** 2
    xt = np.array([d[:4] for d in dates[idx]])
    years = np.unique(xt)
    masks = [np.flatnonzero(xt == year) for year in years]

    def loss(er):
        folds = np.array([np.sqrt(er[m].sum() / ref[m].sum()) for m in masks])
        pooled = np.sqrt(er.sum() / ref.sum())
        return float(
            0.45 * pooled + 0.40 * folds.mean() + 0.15 * folds.max()
        ), folds.tolist()

    results = []
    halves = list(product((0, 21, 63, 189), (False, True)))
    variants = list(product(GROUPS, (0.025, 0.15, 0.75, 3.0), (0.0, 0.5, 1.0)))
    with progress.stage(
        "TXO | apprentissage chronologique avant 2014", len(variants) * len(halves)
    ) as up:
        for j, (half, conditional) in enumerate(halves):
            b = prefix_moments(records, half, conditional)
            for k, (group, ridge, prior) in enumerate(variants):
                rule = dict(
                    half=half,
                    conditional=conditional,
                    group=group,
                    ridge=ridge,
                    prior=prior,
                )
                betas = ratios_for_bank(b, rule)
                h = np.clip(
                    raw + (x * betas[idx]).sum(axis=1),
                    -(side == -1).astype(float),
                    (side == 1).astype(float),
                )
                score, folds = loss((y - h * dx - abs(h) * fee) ** 2)
                results.append(dict(rule=rule, score=score, annual_ratios=folds))
                up(j * len(variants) + k + 1, group)
    best = min(results, key=lambda r: r["score"])
    return dict(asof=records[-1]["date"], years=years.tolist(), **best), results


def evaluate(records, rule, backend, progress, start=None, fit=False, ledger_cb=None):
    bank = prefix_moments(records, rule["half"], rule["conditional"])
    betas = ratios_for_bank(bank, rule)
    rows = []
    with progress.stage("TXO | ratios au départ puis P&L appariés", len(records)) as up:
        for i, r in enumerate(records):
            up(i + 1, r["date"])
            if start and r["date"] < start:
                continue
            if fit:
                x, black, bart, side, y, dx, fee = r["fit"]
            else:
                x, black, bart, side, y, dx, fee = [
                    r[k] for k in ("x", "black", "bartlett", "side", "y", "dx", "fee")
                ]
            if not len(y):
                continue
            h = horizon_hedge(side, black, x, betas[i], backend)
            er = lambda v: y - v * dx - abs(v) * fee

            def se(v):
                e = er(v)
                return float(e @ e)

            row = dict(
                date=r["date"],
                hedge_n=len(y),
                hedge_se_model=se(h),
                hedge_se_bartlett=se(bart),
            )
            if not fit:
                row["hedge_se_classic"] = se(r["classic"])
                if "bf" in r:
                    hf = horizon_hedge(side, r["blackf"], r["xf"], betas[i], backend)
                    row.update(
                        hedge_se_model_refined=se(hf),
                        hedge_se_bartlett_refined=se(r["bf"]),
                    )
            if ledger_cb:
                ledger_cb(i, h, bart, er(h), er(bart))
            rows.append(row)
    return rows


def summary(rows, full=True):
    def stat(rs, ref="bartlett", target="model", blocks=None):
        return inference(
            rs,
            "hedge",
            ref,
            target,
            [5, 1, 10, 20] if blocks is None else blocks,
            10000,
            73091,
        )

    result = dict(primary=stat(rows), start=rows[0]["date"], last=rows[-1]["date"])
    if "hedge_se_model_refined" in rows[0]:
        result["richardson"] = stat(rows, "bartlett_refined", "model_refined", [])
    if "hedge_se_classic" in rows[0]:
        result["classic"] = stat(rows, "classic", blocks=[])
    if full:
        result["years"] = {
            y: stat([r for r in rows if r["date"][:4] == y])
            for y in sorted({r["date"][:4] for r in rows})
        }
    return result


def freeze_record(records, model, protocol_hash):
    from datetime import timedelta
    from .market import iso

    r = model["rule"]
    # Add a dummy next opening to obtain the post-training sufficient slope.
    dummy = {"date": "20140101", "stress": records[-1]["stress"], "gram": None}
    terminal = prefix_moments(records + [dummy], r["half"], r["conditional"])[-1:]
    return dict(
        cutoff="20131231",
        last_open=model["asof"],
        last_label=max(
            (iso(z["date"]) + timedelta(days=1)).strftime("%Y%m%d")
            for z in records
            if z["gram"] is not None
        ),
        protocol_sha256=protocol_hash,
        rule=r,
        feature_names=list(FEATURES),
        cv_years=model["years"],
        cv_annual_ratios=model["annual_ratios"],
        selection_loss=model["score"],
        initial_coefficients=ratios_for_bank(terminal, r)[0].tolist(),
    )
