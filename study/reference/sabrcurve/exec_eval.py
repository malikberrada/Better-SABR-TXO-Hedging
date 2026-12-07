"""Paired, after-cost evaluation of predeclared policies on the same TXO initiations."""

import csv
import gzip
from pathlib import Path
import numpy as np
from .durable_eval import score
from .exec_fit import inputs, loss, name, predict_for
from .exec_train import coefficients, CONTROLS
from .floor_run import unseen_openings

STEPS = (1, 5, 10, 20)
REFERENCES = ("published_060", "published_same_choice", "optimized")
ALL_IDS = (
    "model",
    "optimized",
    "published_060",
    "published_same_choice",
    "model_fixed_leg",
    "control_fixed_leg",
)


def gather(pack, choice, rule, fitted):
    s = pack["state"][choice]
    dates = pack["date"]
    n = len(dates)
    h = np.empty(n)
    q = np.empty(n)
    for y in np.unique(dates // 10000):
        ids = (dates // 10000) == y
        h[ids], q[ids] = predict_for(s, ids, rule, coefficients(fitted, rule, y))
    return h, q


def policies(pack, fitted, progress, rich=False):
    selected = fitted["selected"]
    out = {}
    all_e = []
    first = pack["state"][0]

    def record(label, j, h, q):
        e = loss(pack["cash"][j], h, q)
        e = np.where(pack["ok"][j], e, np.nan)
        if (
            np.any(h * pack["state"][j]["sign"] < -1e-9)
            or np.max(abs(h)) > 3.0000001
            or np.min(q) < -1e-10
            or np.max(q) > 2.0000001
        ):
            raise ValueError("Position exceeds the matched trading limits")
        return (pack["index"][j], h, q, e)

    out["published_060"] = record("published_060", 0, first["old_h"], first["old_q"])
    j = selected["model"]["choice"]
    src = pack["state"][j]
    out["published_same_choice"] = record(
        "published_same_choice", j, src["old_h"], src["old_q"]
    )
    names = [k for k, r in fitted["rules"].items() if r["family"] in CONTROLS]
    lookup = {name(r): [] for r in selected.values()}
    for tag, r in selected.items():
        lookup[name(r)].append("optimized" if tag == "control" else tag)
    with progress.stage(
        "TXO | P&L des règles figées " + ("affinées" if rich else "standard"),
        len(fitted["rules"]),
    ) as up:
        for i, (key, r) in enumerate(fitted["rules"].items(), 1):
            j = r["choice"]
            h, q = gather(pack, j, r, fitted)
            rec = record(key, j, h, q)
            if key in names:
                all_e.append(rec[3])
            for tag in lookup.get(key, []):
                out[tag] = rec
            up(i, key)
    full = np.column_stack(
        [*all_e, out["published_060"][3], out["published_same_choice"][3]]
    )
    return out, full, [*names, "published_060", "published_same_choice"]


def aggregate_daily(dates, counts, arrays, mask):
    dates = dates[mask]
    unique, idx = np.unique(dates, return_inverse=True)
    group = {"dates": unique, "n": np.bincount(idx, weights=counts[mask]).astype(int)}
    for key, arr in arrays.items():
        if np.ndim(arr) == 1:
            group[key] = np.bincount(idx, weights=arr[mask])
        else:
            # One row per contract before the within-session aggregation.
            total = np.zeros((len(unique), arr.shape[1]))
            np.add.at(total, idx, arr[mask])
            group[key] = total
    return group


def comparison(d, model, benchmark, fine_model, fine_ref, mask, blocks=STEPS):
    e, ref = model[mask], benchmark[mask]
    if not len(e):
        return {"n": 0}
    if not np.isfinite(e + ref + fine_model[mask] + fine_ref[mask]).all():
        raise ValueError("Missing side in a matched comparison")
    stats = score(d["date"][mask], e, ref, blocks=blocks, margin_pct=4.0)
    stats["refined_gain_pct"] = float(
        100 * (1 - np.linalg.norm(fine_model[mask]) / np.linalg.norm(fine_ref[mask]))
    )
    return stats


def stress(daily, labels, block=5, draws=10000):
    # The statistic for the main control is frozen in development. This extra audit gives
    # every candidate Bartlett the benefit of its realized performance on the reserve.
    model, refs = daily["ss_model"], daily["ss_controls"]
    total = np.r_[model.sum(), refs.sum(axis=0)]
    gains = 100 * (1 - np.sqrt(total[0] / total[1:]))
    k = int(np.argmin(gains))
    n = len(model)
    if n <= block:
        return {"n": int(daily["n"].sum()), "status": "insufficient_sessions"}
    array = np.column_stack((model, refs))

    def summed(size):
        pad = np.r_[array, array[:size]]
        cs = np.vstack((np.zeros(array.shape[1]), np.cumsum(pad, axis=0)))
        return cs[size : size + n] - cs[:n]

    sums = summed(block)
    last = summed(n % block) if n % block else None
    nblocks = (n + block - 1) // block
    rng = np.random.default_rng(73091)
    boot = np.empty((draws, len(labels)))
    for i in range(0, draws, 100):
        m = min(100, draws - i)
        ids = rng.integers(n, size=(m, nblocks))
        b = (
            sums[ids].sum(axis=1)
            if last is None
            else sums[ids[:, :-1]].sum(axis=1) + last[ids[:, -1]]
        )
        boot[i : i + m] = 100 * (1 - np.sqrt(b[:, :1] / b[:, 1:]))
    lower = np.quantile(boot, 0.025, axis=0)
    fine = 100 * (
        1
        - np.sqrt(daily["fine_ss_model"].sum() / daily["fine_ss_controls"].sum(axis=0))
    )
    return dict(
        n=int(daily["n"].sum()),
        sessions=n,
        comparison_count=len(labels),
        strongest_realized=labels[k],
        gain_pct=float(gains[k]),
        model_rmse_bp=float(np.sqrt(total[0] / daily["n"].sum())),
        lowest_bartlett_rmse_bp=float(np.sqrt(total[k + 1] / daily["n"].sum())),
        conservative_lower_pct=float(np.min(lower)),
        worst_refined_gain_pct=float(np.min(fine)),
        bootstrap_draws=draws,
        block=block,
        controls=[
            dict(
                id=label,
                gain_pct=float(g),
                lower_pct=float(bound),
                refined_gain_pct=float(fg),
            )
            for label, g, bound, fg in zip(labels, gains, lower, fine)
        ],
    )


def write_ledger(out, d, policies1, policies2, masks, progress):
    n = len(d["date"])
    rows = np.arange(n)
    fields = {
        k: d[k]
        for k in (
            "date",
            "close_date",
            "series",
            "strike",
            "side",
            "days",
            "gap",
            "forward",
            "ask",
            "bid1",
            "tx_bid0",
            "tx_ask0",
            "tx_bid1",
            "tx_ask1",
        )
    }
    fields.update(
        {
            k: m
            for k, m in masks.items()
            if k in ("menu", "fixed_leg", "needed_only", "reserve_legacy")
        }
    )
    for tag in ALL_IDS:
        j, h, q, e = policies1[tag]
        fj, fh, fq, fe = policies2[tag]
        for prefix, ind, hh, qq, ee in (("", j, h, q, e), ("fine_", fj, fh, fq, fe)):
            t = prefix + tag + "_"
            for label, values in (
                ("h", hh),
                ("q", qq),
                ("e", ee),
                ("choice", ind),
                ("strike", d["h_strike"][rows, ind]),
                ("side", d["h_side"][rows, ind]),
                ("bid0", d["h_bid"][rows, ind]),
                ("ask1", d["h_ask1"][rows, ind]),
            ):
                fields[t + label] = values
    with (
        gzip.open(out, "wt", encoding="utf-8", newline="") as stream,
        progress.stage("TXO | registre individuel achat, vente et rachat", n) as up,
    ):
        writer = csv.writer(stream)
        writer.writerow(fields)
        for i, row in enumerate(zip(*fields.values()), 1):
            writer.writerow(row)
            if i % 1024 == 0:
                up(i)


def evaluate(d, horizon, fitted, device, out, progress):
    # Filter held strikes before pricing. Selection and annual coefficients are already fixed.
    d = {k: v[d["held"]] for k, v in d.items()}
    n = len(d["date"])
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    all_masks = []
    records = []
    errs = []
    for rich in (False, True):
        pack = inputs(d, horizon, device, progress, refined=rich)
        outp, all_e, labels = policies(pack, fitted, progress, rich)
        ids = [
            0,
            fitted["selected"]["model"]["choice"],
            fitted["selected"]["control"]["choice"],
        ]
        all_masks.append(
            [
                np.logical_and.reduce(pack["ok"][:3]),
                pack["ok"][0],
                np.logical_and.reduce([pack["ok"][i] for i in ids]),
            ]
        )
        records.append(outp)
        errs.append(all_e)
        del pack
    menu, fixed, both = np.asarray(all_masks).all(axis=0)
    date = d["date"]
    after = np.isin(date, list(unseen_openings()))
    reserve = (date >= "20261116") & (d["gap"] == 1) & after & (horizon == 1)
    masks = dict(
        menu=menu,
        needed_only=both,
        fixed_leg=fixed,
        overnight=menu & (d["gap"] == 1),
        closure=menu & (d["gap"] >= 2),
        previous_2019_22=menu & (date < "20230101"),
        recent_2023_26=menu & (date >= "20230101"),
        reserve_legacy=menu & reserve,
    )
    for year in range(int(str(date[0])[:4]), int(str(date[-1])[:4]) + 1):
        masks[str(year)] = (
            menu & (date >= str(year) + "0101") & (date < str(year + 1) + "0101")
        )
    r, fr = records
    summary = {}
    with progress.stage(
        "TXO | mesures et intervalles par blocs de séances", len(masks)
    ) as up:
        for i, (window, mask) in enumerate(masks.items(), 1):
            model = "model_fixed_leg" if window == "fixed_leg" else "model"
            refs = (
                ("control_fixed_leg", "published_060")
                if window == "fixed_leg"
                else REFERENCES
            )
            summary[window] = {
                k: comparison(
                    d,
                    r[model][3],
                    r[k][3],
                    fr[model][3],
                    fr[k][3],
                    mask,
                    STEPS
                    if window in ("menu", "fixed_leg", "needed_only", "reserve_legacy")
                    else (5,),
                )
                for k in refs
            }
            up(i, window)
    daily = aggregate_daily(
        date,
        np.ones(n, int),
        dict(
            ss_model=r["model"][3] ** 2,
            ss_controls=errs[0] ** 2,
            fine_ss_model=fr["model"][3] ** 2,
            fine_ss_controls=errs[1] ** 2,
        ),
        menu,
    )
    daily["labels"] = np.array(labels)
    np.savez_compressed(out / "controls_daily.npz", **daily)
    with progress.stage("TXO | 10 000 tirages face à toutes les références", 1) as up:
        envelope = stress(daily, labels)
        up(1)
    coverage = dict(
        held_with_opening_ask=n,
        original_qualified=int(fixed.sum()),
        all_choices=int(menu.sum()),
        needed_only=int(both.sum()),
        legacy_original=int((fixed & reserve).sum()),
        retained_legacy_pct=float(100 * menu.sum() / max(fixed.sum(), 1)),
    )
    write_ledger(out / "trades.csv.gz", d, r, fr, masks, progress)
    return dict(coverage=coverage, windows=summary, best_of_controls=envelope)
