"""Purged quarterly/yearly information boundaries and jointly available instruments."""

import numpy as np
from threadpoolctl import threadpool_limits
from .exec_model import basis, cash, fit, grid, native_delta, policy, state

from .exec_risk import extend

FOLDS = ((2011, 2014), (2014, 2016), (2016, 2019))


def inputs(d, horizon, device, progress, *, refined=False, opening_only=False):
    st = []
    pnl = []
    oks = []
    with progress.stage(
        "TXO | scénarios natifs et variables disponibles à l’entrée", 4
    ) as up:
        nt = native_delta(d, None, refined, horizon, device)
        up(1, "option cible")
        for j in range(3):
            s = state(d, j, horizon, device, refined=refined, target_native=nt)
            st.append(s)
            if not opening_only:
                c, ok = cash(d, j, s["sign"])
                pnl.append(c)
                oks.append(ok)
            up(j + 2, ("liquidité", "proximité", "spread")[j])
    if opening_only:
        return extend(d, {"state": st}, horizon, device, refined, progress)
    pack = {
        "state": st,
        "cash": pnl,
        "ok": oks,
        "date": d["date"].astype(int),
        "exit": d["close_date"].astype(int),
        "held": d["held"],
    }
    return extend(d, pack, horizon, device, refined, progress)


def on_rows(s, ids):
    return {k: v[ids] for k, v in s.items()}


def train_mask(pack, year, rule):
    use = (
        (~pack["held"])
        & (pack["exit"] < year * 10000 + 101)
        & pack["ok"][rule["choice"]]
    )
    if rule["memory"] == "rolling":
        use &= pack["date"] >= (year - 4) * 10000 + 101
    return use


def name(r):
    return f"{r['family']}/{r['choice']}/{r['ridge']}/{r['memory']}/{r['weight']}"


def predict_for(s, ids, rule, coef):
    return policy(basis(on_rows(s, ids), rule["family"]), coef)


def loss(c, h, q):
    return c[:, 0] + h * c[:, 1] + q * c[:, 2]


def select_rules(d, device, progress):
    if np.any(d["close_date"] > "20181231"):
        raise ValueError("Post-2018 observation in development")
    pack = inputs(d, 1, device, progress)
    common = np.logical_and.reduce(pack["ok"]) & pack["held"]
    rules = grid()
    outcomes = []
    with (
        threadpool_limits(1),
        progress.stage(
            "TXO | validation chronologique sur strikes réservés",
            len(rules) * len(FOLDS),
        ) as up,
    ):
        i = 0
        for r in rules:
            choice = r["choice"]
            s = pack["state"][choice]
            c = pack["cash"][choice]
            ratios = []
            for a, b in FOLDS:
                total = 0.0
                norm = 0.0
                for y in range(a, b) if r["memory"] == "rolling" else (a,):
                    stop = y + 1 if r["memory"] == "rolling" else b
                    # Purge exits at the beginning of the following validation fold.
                    valid = (
                        common
                        & (pack["date"] >= y * 10000 + 101)
                        & (pack["date"] < stop * 10000 + 101)
                        & (pack["exit"] < b * 10000 + 101)
                    )
                    mask = train_mask(pack, y, r)
                    coef = fit(s, c, mask, r)
                    h, q = predict_for(s, valid, r, coef)
                    errs = loss(c[valid], h, q)
                    ref = pack["state"][0]
                    anchor = loss(
                        pack["cash"][0][valid],
                        ref["base_h"][valid],
                        ref["prior"][valid],
                    )
                    total += errs @ errs
                    norm += anchor @ anchor
                ratios.append(float(np.sqrt(total / norm)))
                i += 1
                up(i, name(r))
            outcomes.append(
                dict(
                    rule=r,
                    ratio=ratios,
                    objective=0.45 * np.mean(ratios) + 0.55 * max(ratios),
                )
            )

    def choose(family, j=None):
        subset = [
            x
            for x in outcomes
            if (x["rule"]["family"] in ("bartlett", "cost_bartlett", "risk_bartlett"))
            == family
            and (j is None or x["rule"]["choice"] == j)
        ]
        return min(subset, key=lambda v: (v["objective"], name(v["rule"])))

    best = {
        tag: choose(is_ref, j)["rule"]
        for tag, is_ref, j in [
            ("model", False, None),
            ("control", True, None),
            ("model_fixed_leg", False, 0),
            ("control_fixed_leg", True, 0),
        ]
    }
    return dict(
        candidates=outcomes, selected=best, development=int(common.sum()), folds=FOLDS
    )
