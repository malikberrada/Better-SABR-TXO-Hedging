"""Expanding-origin calibration. Every validation target is a reserved strike."""

import numpy as np
from threadpoolctl import threadpool_limits
from .floor_model import (
    cash,
    opening_inputs,
    fit_rule,
    rule_grid,
    positions,
    net,
    slice_state,
)

FOLDS = (("20110101", "20140101"), ("20140101", "20160101"), ("20160101", "20190101"))


def chronological_fit(data, progress):
    if np.any(data["close_date"] > "20181231"):
        raise ValueError("Post-cutoff outcome in development")
    rules = rule_grid()
    x = opening_inputs(data)
    cost = cash(data)
    folds = []
    scores = [[] for _ in rules]
    with (
        threadpool_limits(1),
        progress.stage(
            "TXO | validation chronologique des couvertures", len(rules) * len(FOLDS)
        ) as up,
    ):
        for j, (a, b) in enumerate(FOLDS):
            train = (data["close_date"] < a) & ~data["held"]
            validation = (data["date"] >= a) & (data["close_date"] < b) & data["held"]
            if not train.any() or not validation.any():
                raise ValueError("Empty chronological fold")
            tr, va = slice_state(x, train), slice_state(x, validation)
            cv = cost[validation]
            folds.append(
                dict(
                    start=a,
                    end_exclusive=b,
                    training=int(train.sum()),
                    validation=int(validation.sum()),
                )
            )
            base = fit_rule(tr, cost[train], rules[0])
            reference = np.linalg.norm(net(cv, *positions(va, rules[0], base)))
            for i, rule in enumerate(rules):
                coeff = base if i == 0 else fit_rule(tr, cost[train], rule)
                err = net(cv, *positions(va, rule, coeff))
                scores[i].append(float(np.linalg.norm(err) / reference))
                up(j * len(rules) + i + 1, rule["name"] + " " + a[:4])
    obj = np.array([0.5 * np.mean(v) + 0.5 * np.max(v) for v in scores])

    def pick(family):
        ids = [i for i, r in enumerate(rules) if r["family"] in family]
        return min(ids, key=lambda i: (obj[i], rules[i]["name"]))

    bests = {
        "model": pick(("conditional", "scenario", "tree")),
        "bartlett_flexible": pick(("bartlett",)),
        "bartlett_051": 0,
    }
    fit = ~data["held"]
    X = slice_state(x, fit)
    C = cost[fit]
    record = dict(
        cutoff="20181231",
        n_fit=int(fit.sum()),
        folds=folds,
        validation={
            r["name"]: dict(ratio_by_fold=v, objective=float(o))
            for r, v, o in zip(rules, scores, obj)
        },
        rules={},
    )
    with (
        threadpool_limits(1),
        progress.stage("TXO | estimation finale sur 2006–2018", len(bests)) as up,
    ):
        for j, (method, k) in enumerate(bests.items(), 1):
            rule = rules[k]
            c = fit_rule(X, C, rule)
            record["rules"][method] = dict(
                rule=rule, coefficients=c if isinstance(c, dict) else c.tolist()
            )
            up(j, method)
    return record
