"""Reproduce the development freeze and the matched four-percent floor test."""

import json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits

from .backend import select
from .confirm_data import month_panel
from .confirm_eval import save_json
from .confirm_run import original_panel
from .dataio import DATA, digest
from .durable_eval import write_ledger
from .durable_run import download, market_panels, specs
from .floor_data import read_primary, enrich, scenario_inputs, session_rows
from .floor_eval import aggregate, csv_report, outcomes, summarize, verdict
from .floor_fit import chronological_fit
from .floor_pool import pooled, pooled_result, precision_check
from .quoted_study import market as prior_market

COHORTS = ("dev", "known", "gap", "supplement")


def frozen():
    seal = json.loads((DATA / "floor_freeze.json").read_text())
    for path, expected in seal["files"].items():
        if digest((DATA.parent / path).read_bytes()) != expected:
            raise ValueError("Frozen floor study differs: " + path)
    return json.loads((DATA / "floor_fitted.json").read_text())


def check_fit(refit, spec):
    if refit["folds"] != spec["folds"] or refit["n_fit"] != spec["n_fit"]:
        raise ValueError("Development sample differs")
    for name, record in refit["rules"].items():
        if record["rule"] != spec["rules"][name]["rule"]:
            raise ValueError("Selected development rule differs: " + name)
        np.testing.assert_allclose(
            record["coefficients"],
            spec["rules"][name]["coefficients"],
            atol=5e-5,
            rtol=5e-5,
        )
    for name, row in refit["validation"].items():
        np.testing.assert_allclose(
            row["ratio_by_fold"],
            spec["validation"][name]["ratio_by_fold"],
            atol=1e-5,
            rtol=1e-5,
        )


def write_market_sample(name, data, fit, out, progress, coverage=None):
    path = out / name
    path.mkdir(parents=True, exist_ok=True)
    with progress.stage("TXO | P&L net par transaction (" + name + ")", 3) as up:
        rows = outcomes(data, fit)
        up(1, "calcul standard et affiné")
        write_ledger(path / "transactions.csv.gz", {**data, **rows})
        up(2, "registre et cotations")
        daily = aggregate(rows)
        np.savez_compressed(path / "daily.npz", **daily)
        up(3, "sommes par séance")
    if coverage is not None:
        save_json(path / "coverage.json", coverage)
    return daily


def published_daily(name):
    hashes = json.loads((DATA / "floor_evidence.json").read_text())
    p = DATA / ("floor_daily_" + name + ".npz")
    if digest(p.read_bytes()) != hashes[p.name]:
        raise ValueError("Published daily evidence differs: " + p.name)
    with np.load(p, allow_pickle=False) as z:
        return dict(z)


def unseen_openings():
    excluded = set()
    for e in ("modern", "extension"):
        with np.load(DATA / ("quoted_daily_" + e + ".npz"), allow_pickle=False) as z:
            excluded.update(z["date"][z["held"] & (z["eligible"] > 0)])
    return excluded


def run(mode, root, out, backend, jobs, progress, refit=False, previous_ledger=None):
    root, out = Path(root), Path(out)
    if not 1 <= jobs <= 32:
        raise ValueError("jobs must be between 1 and 32")
    if mode == "published" and (refit or previous_ledger is not None):
        raise ValueError("--refit and --previous-ledger require --mode market")
    fit = frozen()
    out.mkdir(parents=True, exist_ok=True)
    report = {}
    daily_sets = {}
    with threadpool_limits(1):
        if mode == "market":
            train, test = specs("modern")
            download(root, [*train, *test], True, jobs, progress)
            base = [
                r
                for period in (*train, *test)
                for r in market_panels(root, period, jobs, progress)
            ]
            panel = [r for r in base if r[0].date < "20261116"] + original_panel(root)
            device = select(backend)
            try:
                if previous_ledger is None:
                    prev = out / "baseline-051"
                    prior_market(
                        "modern", panel, root, prev, device, progress, refit=refit
                    )
                    previous_ledger = prev / "hedge_bid_ask.csv.gz"
                for name in COHORTS:
                    coverage = None
                    if name in ("dev", "known"):
                        a, b = (
                            ("20060101", "20190101")
                            if name == "dev"
                            else ("20190101", "20261204")
                        )
                        rows = read_primary(previous_ledger, a, b, progress)
                        use = (
                            panel
                            if name == "known"
                            else [r for r in panel if r[0].date < "20190101"]
                        )
                        enrich(rows, use, progress)
                    else:
                        use = panel
                        excluded = ()
                        if name == "supplement":
                            use = (
                                [r for r in base if r[0].date < "20261101"]
                                + month_panel(root, "202611", "202612")
                                + month_panel(root, "202612", "202612")
                            )
                            excluded = unseen_openings()
                        rows, coverage = session_rows(
                            [r for r in use if r[0].date >= "20190101"],
                            root,
                            progress,
                            kind="gap" if name == "gap" else "overnight",
                            exclude_dates=excluded,
                        )
                    scenario_inputs(rows, use, device, progress)
                    if name == "dev" and refit:
                        reestimated = chronological_fit(rows, progress)
                        check_fit(reestimated, fit)
                        save_json(out / "refit.json", reestimated)
                    daily = write_market_sample(
                        name, rows, fit, out, progress, coverage
                    )
                    daily_sets[name] = daily
                    report[name] = summarize(name, daily, progress)
                    save_json(out / name / "summary.json", report[name])
            finally:
                device.close()
        elif mode == "published":
            for name in COHORTS:
                daily = published_daily(name)
                daily_sets[name] = daily
                report[name] = summarize(name, daily, progress)
                save_json(out / name / "summary.json", report[name])
        else:
            raise ValueError("Unknown floor-study mode")
    decision = verdict(report)
    with progress.stage("TXO | moyenne de tous les intervalles disjoints", 1) as up:
        combined = pooled_result(
            pooled([daily_sets[k] for k in ("known", "gap", "supplement")])
        )
        report["pooled"] = {"all": combined}
        save_json(out / "pooled" / "summary.json", report["pooled"])
        up(1)

    decision.update(
        {
            c: {
                k: {
                    "intervals": z["n"],
                    "active_sessions": z["sessions"],
                    "gain_pct": z["gain_pct"],
                    "ic95": z["ic95"]["5"],
                }
                for k, z in report[c]["all"].items()
            }
            for c in ("known", "gap", "supplement", "pooled")
        }
    )
    save_json(out / "verdict.json", decision)
    precision = {}
    prec_sets = {c: daily_sets[c] for c in ("known", "gap", "supplement")}
    prec_sets["pooled"] = pooled(list(prec_sets.values()))
    with progress.stage(
        "TXO | contrôle indépendant à 100 000 tirages", len(prec_sets)
    ) as up:
        for i, (cohort, d) in enumerate(prec_sets.items(), 1):
            precision[cohort] = precision_check(d)
            up(i, cohort)
    save_json(out / "bootstrap_100000.json", precision)
    csv_report(report, out / "comparaison.csv")
    save_json(out / "coefficients.json", fit["rules"])
    return decision
