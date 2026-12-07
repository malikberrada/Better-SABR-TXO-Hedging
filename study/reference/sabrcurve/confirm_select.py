"""Expanding-window model selection and a separate price fit, before the freeze."""

import numpy as np

from .confirm_model import (
    FEATURES,
    GROUPS,
    ClosingState,
    candidates,
    design_day,
    horizon_hedge,
    pnl_error,
    solve_moments,
)
from .hedge import FEES
from .overlay import book

FOLD_STARTS = (
    "20220101",
    "20220701",
    "20230101",
    "20230701",
    "20240101",
    "20240701",
    "20250101",
)


def precompute(days, progress, backend=None):
    hist = ClosingState()
    records = []
    with progress.stage(
        "Développement | état du marché et moments des P&L", len(days)
    ) as up:
        for i, (d, b, p, fut) in enumerate(days):
            z = design_day(d, b, p, fut, hist, backend)
            m = d.held & np.isfinite(d.change + d.future_move)
            z.update(
                n_eval=int(m.sum()),
                side=d.c[m],
                observed=d.change[m] / d.f[m] * 1e4,
                fee=FEES * d.front / d.f[m],
                dx=d.future_move / d.f[m] * 1e4,
                ref=pnl_error(d, b[m, 2], m),
                x=z["x"][m],
                black=z["black"][m],
            )
            records.append(z)
            up(i + 1, d.date)
    return records


def fit_averages(records):
    sums = {
        k: np.zeros((len(FEATURES) + 1,) * 2) for k in ("option", "session", "robust")
    }
    norms = {k: 0.0 for k in sums}
    for z in records:
        n = z["n_train"]
        if not n:
            continue
        for key in sums:
            w = 1 if key == "option" else 1.0 / n
            if key == "robust":
                w /= np.sqrt(1 + (z["move_bp"] / 180.0) ** 2)
            sums[key] += z["gram"] * w
            norms[key] += n * w
    return {k: sums[k] / norms[k] for k in sums}


def frozen_coeff(averages, rule):
    prior = np.zeros(len(FEATURES))
    prior[4] = rule["prior"]
    return solve_moments(
        averages[rule["weight"]], GROUPS[rule["group"]], prior, rule["ridge"]
    )


def combine(records):
    keys = ("black", "x", "side", "ref", "observed", "fee", "dx")
    return {k: np.concatenate([z[k] for z in records if z["n_eval"]]) for k in keys}


def choose_hedge(records, progress):
    folds = []
    for start, end in zip(FOLD_STARTS, (*FOLD_STARTS[1:], "20250801")):
        averages = fit_averages([r for r in records if r["date"] < start])
        validation = combine([r for r in records if start <= r["date"] < end])
        folds.append((averages, validation))
    results = []
    choices = list(candidates())
    with progress.stage(
        "Couverture TX | validation sur 7 fenêtres chronologiques", len(choices)
    ) as up:
        for i, rule in enumerate(choices):
            ratios = []
            for moments, data in folds:
                h = horizon_hedge(
                    data["side"], data["black"], data["x"], frozen_coeff(moments, rule)
                )
                pnl = data["observed"] - h * data["dx"] - abs(h) * data["fee"]
                ratios.append(float(np.sqrt((pnl @ pnl) / (data["ref"] @ data["ref"]))))
            # Equal weight per half-year with a modest penalty for unstable outcomes.
            score = float(np.mean(ratios) + 0.25 * np.std(ratios))
            results.append(dict(rule=rule, score=score, fold_ratios=ratios))
            up(i + 1, rule["group"])
    best = min(results, key=lambda z: z["score"])
    coef = frozen_coeff(fit_averages(records), best["rule"])
    return {**best, "coefficients": coef.tolist()}, results


def choose_price(days, progress):
    # Systematic, deterministic thinning only in development, irrespective of returns.
    subset = [r for r in days if r[0].date >= "20220101"][::9]
    grid = [(n, w) for n in (2, 5, 9) for w in (0.5, 0.8, 1.0)]
    scores = []
    with progress.stage(
        "Prix TXO | corrections locales sur strikes de validation",
        len(grid) * len(subset),
    ) as up:
        for i, (width, weight) in enumerate(grid):
            se = 0.0
            count = 0
            for j, (d, b, _, _) in enumerate(subset):
                price = book(d, b[:, 0], b[:, 0], width, weight, 0.0)
                m = d.held
                e = (
                    (price.quote(d.f[m], d.k[m], d.t[m], d.c[m]) - d.p[m])
                    / d.f[m]
                    * 10000
                )
                se += e @ e
                count += len(e)
                up(i * len(subset) + j + 1, d.date)
            scores.append(
                dict(
                    width=width, weight=weight, rmse=float(np.sqrt(se / count)), n=count
                )
            )
    return min(scores, key=lambda r: r["rmse"]), scores


def assemble_mixture(records, grid):
    from .confirm_model import memberships

    take = [r for r in records if r["n_train"]]
    membership = memberships([r["regime"] for r in take], grid)
    grams = np.stack([r["gram"] for r in take])
    n = np.array([r["n_train"] for r in take])
    move = np.array([r["move_bp"] for r in take])
    out = {}
    for weight in ("option", "session", "robust"):
        w = np.ones(len(n)) if weight == "option" else 1.0 / n
        if weight == "robust":
            w /= np.sqrt(1 + (move / 180.0) ** 2)
        wm = (w[:, None] * membership).T
        norm = wm @ n
        bank = (wm @ grams.reshape(len(grams), -1)).reshape(
            -1, len(FEATURES) + 1, len(FEATURES) + 1
        )
        out[weight] = (bank, norm)
    return out


def mixture_coeff(bank, rule):
    sums, counts = bank[rule["weight"]]
    average = sums.sum(axis=0) / np.sum(counts)
    # Equivalent number of sessions for the global prior, adjusted to net weights.
    shrink = rule["pool"] * np.sum(counts)
    cols = GROUPS[rule["group"]]
    prior = np.zeros(len(FEATURES))
    prior[4] = rule["prior"]
    experts = np.array(
        [
            solve_moments(
                (s + shrink * average) / (n + shrink), cols, prior, rule["ridge"]
            )
            for s, n in zip(sums, counts)
        ]
    )
    return experts


def choose_mixture(records, progress):
    from itertools import product

    from .confirm_model import memberships

    scores = []
    grids = ("vol", "trend", "intraday", "term")
    rules = list(
        product(
            ("level", "smile", "session", "scenarios", "full"),
            ("option", "session", "robust"),
            (0.025, 0.25, 1.0),
            (0.0, 0.012),
            (0.0, 0.6),
        )
    )
    with progress.stage(
        "Couverture TX | régime de volatilité et chocs observés",
        len(rules) * len(grids),
    ) as up:
        for gi, grid in enumerate(grids):
            folds = []
            for start, end in zip(FOLD_STARTS, (*FOLD_STARTS[1:], "20250801")):
                before = [r for r in records if r["date"] < start]
                after = [r for r in records if start <= r["date"] < end and r["n_eval"]]
                val = combine(after)
                day_weights = memberships([r["regime"] for r in after], grid)
                val["weights"] = np.repeat(
                    day_weights, [r["n_eval"] for r in after], axis=0
                )
                folds.append((assemble_mixture(before, grid), val))
            for j, (group, weight, ridge, pool, prior) in enumerate(rules):
                rule = dict(
                    grid=grid,
                    group=group,
                    weight=weight,
                    ridge=ridge,
                    pool=pool,
                    prior=prior,
                )
                ratios = []
                for bank, val in folds:
                    coeff = mixture_coeff(bank, rule)
                    h = val["black"] + ((val["x"] @ coeff.T) * val["weights"]).sum(
                        axis=1
                    )
                    h = np.clip(
                        h,
                        -(val["side"] == -1).astype(float),
                        (val["side"] == 1).astype(float),
                    )
                    pnl = val["observed"] - h * val["dx"] - abs(h) * val["fee"]
                    ratios.append(
                        float(np.sqrt((pnl @ pnl) / (val["ref"] @ val["ref"])))
                    )
                score = float(np.mean(ratios) + 0.25 * np.std(ratios))
                scores.append(dict(rule=rule, score=score, fold_ratios=ratios))
                up(gi * len(rules) + j + 1, grid)
    best = min(scores, key=lambda z: z["score"])
    bank = assemble_mixture(records, best["rule"]["grid"])
    return {
        **best,
        "kind": "mixture",
        "experts": mixture_coeff(bank, best["rule"]).tolist(),
    }, scores
