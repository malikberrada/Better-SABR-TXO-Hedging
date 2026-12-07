"""Paired session-block tests of the four-percent relative RMSE margin."""

import csv
from pathlib import Path
import numpy as np
from .durable_eval import score
from .floor_model import opening_inputs, cash, positions, net
from .floor_data import KEYS

METHODS = ("model", "bartlett_051", "bartlett_flexible")
BLOCKS = (1, 5, 10, 20)


def outcomes(data, fit):
    result = {k: data[k] for k in KEYS}
    for fine in (False, True):
        x = opening_inputs(data, fine)
        c = cash(data, fine)
        prefix = "fine_" if fine else ""
        for method in METHODS:
            spec = fit["rules"][method]
            h, q = positions(x, spec["rule"], spec["coefficients"])
            if (
                np.any(h * x["h0"] < -1e-12)
                or np.any(abs(h) > 3 + 1e-8)
                or np.any((q < 0) | (q > 2.0 + 1e-8))
            ):
                raise ValueError(
                    "Invalid opening positions or change of required future side"
                )
            result[prefix + "h_" + method], result[prefix + "q_" + method] = h, q
            result[prefix + "e_" + method] = net(c, h, q)
    return result


def aggregate(rows):
    labels = 2 * rows["date"].astype(np.int64) + rows["held"]
    ids, idx = np.unique(labels, return_inverse=True)
    day = dict(
        date=(ids // 2).astype(str), held=(ids % 2).astype(bool), n=np.bincount(idx)
    )
    for m in METHODS:
        e = rows["e_" + m]
        for p in ("", "fine_"):
            err = rows[p + "e_" + m]
            if not np.isfinite(err).all():
                raise ValueError("Non-finite actual hedging P&L")
            day[p + "ss_" + m] = np.bincount(idx, weights=err**2)
        day["abs_" + m] = np.bincount(idx, weights=np.abs(e))
        maxerr = np.zeros(len(ids))
        np.maximum.at(maxerr, idx, np.abs(e))
        day["max_" + m] = maxerr
    return day


def window_ranges(cohort):
    if cohort == "dev":
        return {
            "training": ("20060101", "20190101", False),
            "held_development": ("20060101", "20190101", True),
        }
    windows = {
        "all": ("20190101", "20261204", True),
        "2019_2022": ("20190101", "20230101", True),
        "2023_2026": ("20230101", "20261204", True),
        "six_years": ("20190101", "20250101", True),
        "known_year": ("20250801", "20260731", True),
        "original": ("20261116", "20261204", True),
    }
    for year in range(2019, 2027):
        windows[str(year)] = (
            str(year) + "0101",
            min("20261204", str(year + 1) + "0101"),
            True,
        )
    return windows


def compare(d, ref, blocks):
    dates = d["date"]
    n = int(d["n"].sum())
    if not n:
        return {"n": 0, "sessions": 0}
    a, b = d["ss_model"], d["ss_" + ref]
    record = score(dates, np.sqrt(a), np.sqrt(b), blocks=blocks, margin_pct=4.0)
    if b.sum() <= 0:
        return dict(n=n, sessions=len(dates), status="Zero benchmark loss")
    result = {
        key: record[key]
        for key in (
            "gain_pct",
            "sessions",
            "ic95",
            "ic975",
            "winning_sessions",
            "one_sided_centered_bootstrap_p_margin4",
            "leave_one_out_pct",
        )
        if key in record
    }
    result.update(
        n=n,
        first_open=str(min(dates)),
        last_open=str(max(dates)),
        model_rmse=float(np.sqrt(a.sum() / n)),
        reference_rmse=float(np.sqrt(b.sum() / n)),
        model_mae=float(d["abs_model"].sum() / n),
        reference_mae=float(d["abs_" + ref].sum() / n),
        model_max=float(d["max_model"].max()),
        reference_max=float(d["max_" + ref].max()),
        refined_gain=float(
            100 * (1 - np.sqrt(d["fine_ss_model"].sum() / d["fine_ss_" + ref].sum()))
        ),
    )
    result["margin4_pass"] = (
        bool(result["ic95"]["5"][0] > 4.0) if "5" in result["ic95"] else None
    )
    years = np.asarray([t[:4] for t in dates])
    if len(np.unique(years)) > 1:
        result["leave_year_out"] = {
            y: float(100 * (1 - np.sqrt(a[years != y].sum() / b[years != y].sum())))
            for y in np.unique(years)
            if b[years != y].sum() > 0
        }
    return result


def summarize(cohort, daily, progress):
    result = {}
    windows = window_ranges(cohort)
    with progress.stage(
        "TXO | marges de RMSE et bootstrap apparié (" + cohort + ")", len(windows)
    ) as up:
        for i, (name, (a, b, held)) in enumerate(windows.items(), 1):
            mask = (daily["date"] >= a) & (daily["date"] < b) & (daily["held"] == held)
            d = {k: v[mask] for k, v in daily.items()}
            lengths = (
                BLOCKS
                if name in ("all", "2019_2022", "2023_2026", "original")
                else (5,)
            )
            result[name] = {ref: compare(d, ref, lengths) for ref in METHODS[1:]}
            up(i, name)
    return result


def verdict(summaries):
    out = {}
    for ref in METHODS[1:]:
        z = [summaries[key]["all"][ref] for key in ("known", "gap")]
        lows = [s["ic95"]["5"][0] for s in z]
        out[ref] = dict(
            lower_joint_min=min(lows),
            per_cohort_lower=lows,
            established_for_two_historical_cohorts=bool(min(lows) > 4.0),
            minimum_over_block_sensitivities=min(
                lo for s in z for lo, _ in s["ic95"].values()
            ),
        )
    out["joint_four_comparisons_lower"] = min(
        summaries[c]["all"][ref]["ic975"]["5"][0]
        for c in ("known", "gap")
        for ref in METHODS[1:]
    )
    out["prospective_confirmed"] = False
    return out


def csv_report(results, path):
    with Path(path).open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "cohort",
                "window",
                "benchmark",
                "intervals",
                "sessions",
                "rmse_model_bp",
                "rmse_benchmark_bp",
                "mae_model_bp",
                "mae_benchmark_bp",
                "maximum_model_bp",
                "gain_pct",
                "ci95_lower_5",
                "ci95_upper_5",
                "p_margin4",
                "richardson_gain_pct",
                "lower_exceeds_4",
            ]
        )
        for c, s in results.items():
            for name, rs in s.items():
                for ref, r in rs.items():
                    ci = r.get("ic95", {}).get("5", (None, None))
                    w.writerow(
                        [
                            c,
                            name,
                            ref,
                            r["n"],
                            r["sessions"],
                            *[
                                r.get(k)
                                for k in (
                                    "model_rmse",
                                    "reference_rmse",
                                    "model_mae",
                                    "reference_mae",
                                    "model_max",
                                    "gain_pct",
                                )
                            ],
                            *ci,
                            r.get("one_sided_centered_bootstrap_p_margin4"),
                            r.get("refined_gain"),
                            r.get("margin4_pass"),
                        ]
                    )
