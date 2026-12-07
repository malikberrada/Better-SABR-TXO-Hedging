"""Fit a fixed grid of competitor portfolios using only matured, nonreserved trades."""

import numpy as np
from .exec_fit import inputs, train_mask, name
from .exec_model import grid, fit

CONTROLS = ("bartlett", "cost_bartlett", "risk_bartlett")


def training_book(development, later, until):
    parts = [
        (d, (~d["held"]) & (d["close_date"] < str(until) + "0101"))
        for d in (development, later)
    ]
    keys = development.keys()
    out = {k: np.concatenate([d[k][m] for d, m in parts]) for k in keys}
    if out["held"].any():
        raise ValueError("Reserved training trade")
    return out


def fit_years(development, later, selection, device, progress, first=2019, last=2026):
    data = training_book(development, later, last)
    pack = inputs(data, 1, device, progress)
    rules = {name(r): r for r in grid() if r["family"] in CONTROLS}
    rules.update({name(r): r for r in selection["selected"].values()})
    fits = {}
    audit = {}
    total = sum(
        (last - first + 1 if r["memory"] == "rolling" else 1) for r in rules.values()
    )
    with progress.stage(
        "TXO | estimation causale de toutes les références et du modèle", total
    ) as up:
        step = 0
        for key, r in rules.items():
            fits[key] = {}
            audit[key] = {}
            for y in range(first, last + 1) if r["memory"] == "rolling" else [first]:
                train = train_mask(pack, y, r)
                coef = fit(
                    pack["state"][r["choice"]], pack["cash"][r["choice"]], train, r
                )
                fits[key][str(y)] = coef.tolist()
                audit[key][str(y)] = dict(
                    n=int(train.sum()),
                    last_exit=int(pack["exit"][train].max()),
                    first_open=int(pack["date"][train].min()),
                )
                step += 1
                up(step, key + " " + str(y))
    return dict(
        rules=rules, coefficients=fits, audit=audit, selected=selection["selected"]
    )


def coefficients(fitted, rule, year):
    years = fitted["coefficients"][name(rule)]
    k = str(year) if rule["memory"] == "rolling" else min(years)
    if k not in years:
        raise ValueError("Missing causal calibration for " + str(year))
    return np.asarray(years[k], float)
