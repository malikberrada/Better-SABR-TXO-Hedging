"""Evaluate the frozen 0.7 model on the next calendar reserve once the last close is available."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
from threadpoolctl import threadpool_limits
from .backend import select
from .confirm_data import months
from .confirm_eval import save_json
from .confirm_run import fetch, sources_for
from .dataio import DATA, atomic, digest
from .durable_run import market_panels
from .exec_data import build
from .exec_eval import evaluate
from .exec_fit import inputs, train_mask
from .exec_history import enrich_history
from .exec_model import fit
from .exec_run import export, frozen
from .floor_forward import START, END, download_future, status
from .progress import Progress


def prospective_status(today=None):
    state = status(today)
    state["freeze_sha256"] = digest((DATA / "exec_freeze.json").read_bytes())
    state["component"] = "Bartlett comparison family"
    return state


def update_year(fitted, historical, year, device, progress):
    # Exit and reserved-strike purges happen before estimating even the conditional features.
    start, end = str(year - 4) + "0101", str(year) + "0101"
    keep = (
        (~historical["held"])
        & (historical["date"] >= start)
        & (historical["close_date"] < end)
    )
    if not keep.any():
        raise ValueError("No matured training trades for the next year")
    pack = inputs({k: v[keep] for k, v in historical.items()}, 1, device, progress)
    result = deepcopy(fitted)
    rules = [(k, r) for k, r in result["rules"].items() if r["memory"] == "rolling"]
    with progress.stage(
        "TXO | mise à jour annuelle sur les opérations déjà closes", len(rules)
    ) as up:
        for i, (k, r) in enumerate(rules, 1):
            m = train_mask(pack, year, r)
            if not m.any():
                raise ValueError("No eligible training observations for " + k)
            j = r["choice"]
            theta = fit(pack["state"][j], pack["cash"][j], m, r)
            result["coefficients"][k][str(year)] = theta.tolist()
            result["audit"][k][str(year)] = dict(
                n=int(m.sum()),
                last_exit=int(pack["exit"][m].max()),
                first_open=int(pack["date"][m].min()),
            )
            up(i, k)
    return result


def joined_sources(cache, jobs, progress):
    prior = sources_for(months("201801", "202611"))
    hashes = json.loads((DATA / "durable_sources.json").read_bytes())
    fetch(cache, prior, jobs, progress, manifest=hashes)
    captured = download_future(cache, jobs, progress)
    future = json.loads((captured / "sources.json").read_bytes())
    joined = cache / "execution-forward-market"
    entries = [(cache / k, hashes[k]) for k in sorted(prior)]
    entries.extend((captured / k, v["sha256"]) for k, v in sorted(future.items()))
    with progress.stage("TAIFEX | jonction des archives vérifiées", len(entries)) as up:
        for i, (src, sha) in enumerate(entries, 1):
            dest = joined / src.name
            if not dest.exists() or digest(dest.read_bytes()) != sha:
                raw = src.read_bytes()
                if digest(raw) != sha:
                    raise ValueError("Source changed: " + src.name)
                atomic(dest, raw)
            up(i, src.name)
    return joined


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--status", action="store_true")
    p.add_argument("--cache", type=Path, default=Path("sabr-cache"))
    p.add_argument("--out", type=Path, default=Path("sabr-execution-forward"))
    p.add_argument("--backend", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument(
        "--progress", choices=("auto", "always", "plain", "off"), default="auto"
    )
    a = p.parse_args()
    if not 1 <= a.jobs <= 32:
        p.error("jobs must be between 1 and 32")
    frozen_fit = frozen()
    state = prospective_status()
    print(json.dumps(state, indent=2), flush=True)
    if a.status or state["status"] != "ready_to_check_archives":
        return
    pr = Progress(a.progress)
    with threadpool_limits(1):
        joined = joined_sources(a.cache, a.jobs, pr)
        panel = [
            row
            for row in market_panels(joined, ("201801", END[:6], 0.06), a.jobs, pr)
            if row[0].date <= END
        ]
        training = build(
            [r for r in panel if "20230101" <= r[0].date <= "20261231"],
            joined,
            "20261231",
            pr,
            steps=(1,),
        )
        enrich_history(
            training, [r for r in panel if r[0].date <= "20261231"], joined, pr
        )
        device = select(a.backend)
        try:
            fitted = update_year(frozen_fit, training[1], 2027, device, pr)
            save_json(a.out / "calibration.json", fitted)
            test = build(
                [r for r in panel if START <= r[0].date < END], joined, END, pr
            )
            enrich_history(test, panel, joined, pr)
            reports = {}
            for step, rows in test.items():
                reports[step] = evaluate(
                    rows, step, fitted, device, a.out / f"horizon_{step}", pr
                )
                for k in ("reserve_legacy", "recent_2023_26", "previous_2019_22"):
                    reports[step]["windows"].pop(k, None)
                reports[step]["coverage"].pop("legacy_original", None)
                save_json(a.out / f"horizon_{step}" / "summary.json", reports[step])
        finally:
            device.close()
        print(json.dumps(export(reports, a.out), indent=2))


if __name__ == "__main__":
    main()
