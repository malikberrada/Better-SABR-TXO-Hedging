"""Regenerate the optimized Bartlett comparison from exchange books or daily evidence."""

import csv
import gzip
import json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from .backend import select
from .confirm_data import month_panel
from .confirm_eval import save_json
from .dataio import DATA, digest
from .durable_run import download, market_panels, specs
from .exec_data import build, load_npz
from .exec_eval import evaluate, stress
from .exec_fit import select_rules
from .exec_history import enrich_history
from .exec_train import fit_years


def frozen():
    seal = json.loads((DATA / "exec_freeze.json").read_bytes())
    for k, h in seal["files"].items():
        path = DATA.parent / k
        # CPU reproduction verifies the originally sealed C++ and CUDA sources.
        # Also verify the original GPU images if a full distribution supplies them.
        if k in {"native/kernels.ptx", "native/kernels_sm86.cubin"} and not path.exists():
            continue
        if digest(path.read_bytes()) != h:
            raise ValueError("Study freeze mismatch: " + k)
    return json.loads(
        gzip.decompress((DATA / "exec_coefficients.json.gz").read_bytes())
    )


def market_data(cache, jobs, progress, need_dev):
    train, test = specs("modern")
    # A year of warm-up matches the future-facing post-2018 nonreserved quote-sensitivity filter.
    warm = train if need_dev else [("201801", "201812", 0.06)]
    download(cache, [*warm, *test], True, jobs, progress)
    dev_panel = [r for sp in warm for r in market_panels(cache, sp, jobs, progress)]
    base = [r for sp in test for r in market_panels(cache, sp, jobs, progress)]
    post = (
        [r for r in base if r[0].date < "20261101"]
        + month_panel(cache, "202611", "202612")
        + month_panel(cache, "202612", "202612")
    )
    later = build(post, cache, "20261204", progress)
    enrich_history(
        later, [r for r in dev_panel if r[0].date >= "20180101"] + post, cache, progress
    )
    if not need_dev:
        return None, later
    dev = build(dev_panel, cache, "20181231", progress, steps=(1,))
    enrich_history(dev, dev_panel, cache, progress)
    return dev[1], later


def verify_refit(actual, stored, cv):
    expected = json.loads((DATA / "exec_selection.json").read_bytes())
    if cv["selected"] != expected["selected"] or set(actual["rules"]) != set(
        stored["rules"]
    ):
        raise ValueError("Different selected rule or benchmark grid")
    for aa, bb in zip(cv["candidates"], expected["candidates"], strict=True):
        if aa["rule"] != bb["rule"]:
            raise ValueError("Different candidate")
        np.testing.assert_allclose(aa["ratio"], bb["ratio"], rtol=5e-7, atol=5e-8)
    if actual["audit"] != stored["audit"]:
        raise ValueError("Training membership differs")
    for k, v in actual["coefficients"].items():
        for yr, theta in v.items():
            np.testing.assert_allclose(
                theta, stored["coefficients"][k][yr], rtol=1e-5, atol=2e-6
            )


def summary_row(z):
    return dict(
        n=z["n"],
        sessions=z["sessions"],
        model_rmse_bp=z["model_rmse_bp"],
        reference_rmse_bp=z["ref_rmse_bp"],
        gain_pct=z["gain_pct"],
        ic95=z["ic95"].get("5"),
        richardson_gain_pct=z["refined_gain_pct"],
    )


def export(reports, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "comparaison.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "sessions_de_detention",
                "echantillon",
                "reference",
                "intervalles",
                "seances",
                "rmse_modele_pb",
                "rmse_reference_pb",
                "gain_pct",
                "ic95_bas",
                "ic95_haut",
                "gain_richardson_pct",
                "mae_modele_pb",
                "p95_modele_pb",
                "max_modele_pb",
            ]
        )
        for step, r in reports.items():
            for window, records in r["windows"].items():
                for key, z in records.items():
                    if z["n"]:
                        w.writerow(
                            [
                                step,
                                window,
                                key,
                                z["n"],
                                z["sessions"],
                                z["model_rmse_bp"],
                                z["ref_rmse_bp"],
                                z["gain_pct"],
                                *z["ic95"].get("5", [None, None]),
                                z["refined_gain_pct"],
                                z["model_mae_bp"],
                                z["model_p95_bp"],
                                z["model_max_bp"],
                            ]
                        )
    with (out / "tous_les_bartlett.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        w = csv.writer(f)
        w.writerow(
            [
                "sessions_de_detention",
                "reference",
                "gain_pct",
                "borne_inferieure_pct",
                "gain_richardson_pct",
            ]
        )
        for step, r in reports.items():
            for row in r["best_of_controls"]["controls"]:
                w.writerow(
                    [
                        step,
                        row["id"],
                        row["gain_pct"],
                        row["lower_pct"],
                        row["refined_gain_pct"],
                    ]
                )
    verdict = {}
    for step, r in reports.items():
        envelope = r["best_of_controls"]
        verdict[str(step)] = {
            "coverage": r["coverage"],
            "comparisons": {k: summary_row(v) for k, v in r["windows"]["menu"].items()},
            "strongest_realized": {
                k: v for k, v in envelope.items() if k != "controls"
            },
        }
    verdict["lower_exceeds_4_both_optimized"] = all(
        x["windows"]["menu"]["optimized"]["ic95"]["5"][0] > 4 for x in reports.values()
    )
    verdict["lower_exceeds_4_all_tested_both_horizons"] = all(
        x["best_of_controls"]["conservative_lower_pct"] > 4 for x in reports.values()
    )
    save_json(out / "verdict.json", verdict)
    return verdict


def run(mode, cache, out, backend, jobs, progress, refit=False):
    if not 1 <= jobs <= 32:
        raise ValueError("jobs must be between 1 and 32")
    if mode == "published" and refit:
        raise ValueError("--refit requires --mode market")
    out, cache = Path(out), Path(cache)
    out.mkdir(parents=True, exist_ok=True)
    f = frozen()
    reports = {}
    with threadpool_limits(1):
        if mode == "published":
            manifest = json.loads((DATA / "exec_evidence.json").read_bytes())
            with progress.stage(
                "TXO | empreintes des résultats et des statistiques journalières",
                len(manifest),
            ) as up:
                for i, (k, h) in enumerate(manifest.items(), 1):
                    if digest((DATA / k).read_bytes()) != h:
                        raise ValueError("Published evidence differs: " + k)
                    up(i, k)
            for step in (1, 2):
                report = json.loads(
                    gzip.decompress((DATA / f"exec_result_{step}.json.gz").read_bytes())
                )
                daily = load_npz(DATA / f"exec_daily_{step}.npz")
                with progress.stage(
                    f"TXO | bootstrap face à toutes les références, horizon {step}", 1
                ) as up:
                    report["best_of_controls"] = stress(daily, daily["labels"].tolist())
                    up(1)
                reports[step] = report
                save_json(out / f"horizon_{step}" / "summary.json", report)
        elif mode == "market":
            d, later = market_data(cache, jobs, progress, refit)
            device = select(backend)
            try:
                if refit:
                    cv = select_rules(d, device, progress)
                    estimated = fit_years(d, later[1], cv, device, progress)
                    verify_refit(estimated, f, cv)
                    save_json(out / "validation.json", cv)
                    save_json(out / "calibration.json", estimated)
                for step, data in later.items():
                    reports[step] = evaluate(
                        data, step, f, device, out / f"horizon_{step}", progress
                    )
                    save_json(out / f"horizon_{step}" / "summary.json", reports[step])
            finally:
                device.close()
        else:
            raise ValueError("Unknown mode")
    return export(reports, out)
