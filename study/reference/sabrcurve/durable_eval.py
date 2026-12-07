"""Paired, all-contract evaluation for one or two instruments."""

import csv
import gzip
import numpy as np
from .durable_fit import rows, prediction, err, take
from .durable_pair_fit import policy, pnl


def single_ledger(panel, frames, est, rule, held=True):
    q = rows(frames, held)
    if q is None:
        return None
    delta = prediction(est, q) @ np.array(rule["weights"])
    coords = {k: [] for k in ("series", "strike", "strict")}
    for (d, _, _, _), f in zip(panel, frames):
        m = (f.held if held else ~f.held) & np.isfinite(f.y + f.move)
        if not m.any():
            continue
        strict = np.zeros(len(d.c), bool)
        for s in np.unique(d.series):
            group = d.series == s
            strict[group] = (
                np.sum(group & ~d.held & (abs(np.log(d.k / d.f)) <= 0.06)) >= 8
            )
        for key, x in [("series", d.series), ("strike", d.k), ("strict", strict)]:
            coords[key].append(x[m])
    out = {
        **{k: np.concatenate(v) for k, v in coords.items()},
        **{k: q[k] for k in ("date", "side", "move", "fee", "y")},
        "h_model": delta,
        "h_bartlett": q["a"][:, 0],
        "h_classic": q["a"][:, 2],
    }
    for key in ("model", "bartlett", "classic"):
        out["e_" + key] = err(q, out["h_" + key])
    return out


def pair_ledger(pairs, est, rule, held=True):
    if pairs is None:
        return None
    use = pairs["held"] if held else ~pairs["held"]
    d = take(pairs, use)
    if not len(d["date"]):
        return None
    holdings = policy(est, rule, d)
    out = {
        k: d[k]
        for k in (
            "date",
            "series",
            "strike",
            "side",
            "strict",
            "hedge_strike",
            "hedge_side",
            "y",
            "move",
            "fee",
            "option_mid",
            "spread",
            "option_fee",
        )
    }
    for k, (h, q) in holdings.items():
        out["h_" + k] = h
        out["q_" + k] = q
        out["e_" + k] = pnl(d, h, q)
        out["gross_" + k] = pnl(d, h, q, 0.0)
        out["double_" + k] = pnl(d, h, q, 2.0)
    return out


def write_ledger(out, d):
    if d is None:
        return
    with gzip.open(out, "wt", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(d)
        writer.writerows(zip(*d.values()))


def score(dates, model, ref, blocks=(5,), seed=73091, draws=10000, margin_pct=5.0):
    if not len(model):
        return {"n": 0, "sessions": 0, "status": "no eligible observations"}
    date, idx = np.unique(dates, return_inverse=True)
    N = len(date)
    n = len(model)
    m = np.bincount(idx, weights=model**2)
    b = np.bincount(idx, weights=ref**2)
    gain = lambda a, z: 100.0 * (1.0 - np.sqrt(a / z))
    if b.sum() <= 0:
        return dict(n=n, sessions=N, status="zero benchmark loss")
    res = dict(
        n=n,
        sessions=N,
        model_rmse_bp=float(np.sqrt(m.sum() / n)),
        ref_rmse_bp=float(np.sqrt(b.sum() / n)),
        gain_pct=float(gain(m.sum(), b.sum())),
        model_mae_bp=float(abs(model).mean()),
        ref_mae_bp=float(abs(ref).mean()),
        model_max_bp=float(abs(model).max()),
        ref_max_bp=float(abs(ref).max()),
        model_p95_bp=float(np.quantile(abs(model), 0.95)),
        ref_p95_bp=float(np.quantile(abs(ref), 0.95)),
        winning_sessions=int(np.sum(m < b)),
        ic95={},
        ic975={},
    )
    if N > 1:
        use = b.sum() > b
        if use.any():
            leave = gain(m.sum() - m[use], b.sum() - b[use])
            res["leave_one_out_pct"] = [float(leave.min()), float(leave.max())]
    margin_ratio = (1.0 - margin_pct / 100.0) ** 2
    for L in blocks:
        if N <= L:
            continue
        rng = np.random.default_rng(seed)
        boot = []
        diff = []
        for start in range(0, draws, 160):
            anchor = rng.integers(N, size=(min(160, draws - start), (N + L - 1) // L))
            ids = ((anchor[:, :, None] + np.arange(L)) % N).reshape(len(anchor), -1)[
                :, :N
            ]
            mb = m[ids].sum(axis=1)
            bb = b[ids].sum(axis=1)
            ok = bb > 0
            boot.extend(gain(mb[ok], bb[ok]))
            diff.extend(margin_ratio * bb[ok] - mb[ok])
        if not boot:
            continue
        res["ic95"][str(L)] = np.quantile(boot, [0.025, 0.975]).tolist()
        res["ic975"][str(L)] = np.quantile(boot, [0.0125, 0.9875]).tolist()
        if L == 5:
            stat = margin_ratio * b.sum() - m.sum()
            res[f"one_sided_centered_bootstrap_p_margin{margin_pct:g}"] = float(
                (1 + np.sum(np.asarray(diff) - stat >= stat)) / (1 + len(diff))
            )
    return res


def summary(one, pair, counts, a, z, full=False, strict=False):
    def subset(d):
        if d is None:
            return None
        m = (d["date"] >= a) & (d["date"] < z)
        if strict:
            m &= d["strict"]
        return take(d, m) if m.any() else None

    one, pair = subset(one), subset(pair)
    if strict:
        cover = dict(
            eligible=len(one["date"]) if one is not None else 0,
            paired=len(pair["date"]) if pair is not None else 0,
        )
    else:
        cover = {
            k: sum(r[k] for r in counts if a <= r["date"] < z)
            for k in ["eligible", "opening_choice", "paired"]
        }
    report = {
        "open_from": a,
        "last_close": z,
        "coverage": cover,
        "single": {},
        "pair": {},
    }
    for key, d, ref in [("single", one, "bartlett"), ("pair", pair, "bartlett_pair")]:
        if d is None:
            report[key] = {"n": 0, "sessions": 0, "status": "no eligible observations"}
            continue
        s = score(d["date"], d["e_model"], d["e_" + ref], (5, 1, 10, 20))
        if key == "single":
            s["vs_classic"] = score(d["date"], d["e_model"], d["e_classic"], ())
        else:
            for tag in ("bartlett_single", "bartlett_vega", "bartlett_gamma"):
                s["vs_" + tag] = score(d["date"], d["e_model"], d["e_" + tag], (5,))
            for tag in ("gross", "double"):
                s[tag] = score(d["date"], d[tag + "_model"], d[tag + "_" + ref], (5,))
            for tag in ("model", ref, "bartlett_vega"):
                h, q = d["h_" + tag], d["q_" + tag]
                cost = abs(h) * d["fee"] + q * (d["spread"] + d["option_fee"])
                s[tag + "_holdings"] = {
                    "average_option_qty": float(np.mean(q)),
                    "options_used": int((q > 1e-7).sum()),
                    "mean_total_cost_bp": float(cost.mean()),
                    "mean_option_spread_bp": float(np.mean(q * d["spread"])),
                }
        if "f_model" in d:
            s["richardson"] = score(d["date"], d["f_model"], d["f_" + ref], ())
        if full:
            s["years"] = {}
            for year in sorted({d0[:4] for d0 in d["date"]}):
                i = np.char.startswith(d["date"], year)
                s["years"][year] = score(
                    d["date"][i], d["e_model"][i], d["e_" + ref][i], (5,)
                )
        report[key] = s
    return report


def attach_refinement(old, new, ref):
    if old is None and new is None:
        return
    if old is None or new is None:
        raise ValueError("Changed refined sample")
    for k in ("date", "series", "strike", "side", "hedge_strike", "hedge_side"):
        if k in old and not np.array_equal(old[k], new[k]):
            raise ValueError("Changed refined identifiers: " + k)
    for name in ("model", ref):
        old["f_" + name] = new["e_" + name]
