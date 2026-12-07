"""Reproducible archival, extension and paired two-instrument studies."""

import gzip
import json
import sys
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from .backend import select
from .confirm_data import months, month_panel
from .confirm_eval import save_json
from .confirm_run import fetch, original_panel, sources_for
from .dataio import DATA, digest
from .durable_fit import frozen_fit, select_model, take
from .durable_integrity import check_development
from .durable_prices import price_windows
from .durable_exits import OriginalExits
from .durable_pair_fit import select_pair, PairHedge
from .durable_pair import build_pairs
from .durable_eval import (
    single_ledger,
    pair_ledger,
    write_ledger,
    attach_refinement,
    summary,
    score,
)

WINDOWS = {
    "early": {
        "new_two_years": ("20040101", "20051231"),
        "new_strict": ("20040101", "20051231"),
    },
    "modern": {
        "six_years": ("20190101", "20241231"),
        "early_sixyear_half": ("20190101", "20211231"),
        "late_sixyear_half": ("20220101", "20241231"),
        "old_five_years_reused": ("20140101", "20181231"),
        "original": ("20261116", "20261204"),
        "known_year": ("20250801", "20260731"),
        "august": ("20260801", "20260830"),
        "october": ("20261001", "20261019"),
        "known_13_months": ("20250801", "20260830"),
    },
    "extension": {
        "new_dates": ("20060101", "20241231"),
        "new_dates_2006_2012": ("20060101", "20121231"),
        "new_dates_2013_2018": ("20130101", "20181231"),
        "new_dates_2019_2024": ("20190101", "20241231"),
        "new_expiries": ("20060101", "20241231"),
        "all_extended": ("20060101", "20241231"),
    },
}
EARLY_TRAIN = ("200112", "200312", 0.20)
MODERN_TRAIN = (("200601", "201312", 0.06), ("201401", "201812", 0.06))
FALLBACK_TRAIN = (EARLY_TRAIN,)
EARLY_TEST = ("200401", "200512", 0.20)
CORE_TEST = (
    ("201901", "202412", 0.06),
    ("202501", "202507", 0.06),
    ("202508", "202607", 0.06),
    ("202608", "202611", 0.06),
)
EXT_TEST = (
    EARLY_TEST,
    ("200601", "201312", 0.20),
    ("201401", "201812", 0.20),
    ("201901", "202412", 0.20),
)


def specs(era):
    train = FALLBACK_TRAIN if era in ("early", "extension") else MODERN_TRAIN
    test = (
        (EARLY_TEST,)
        if era == "early"
        else EXT_TEST
        if era == "extension"
        else CORE_TEST
    )
    return train, test


def pins(era):
    freezer = json.loads((DATA / "durable_freezes.json").read_text())["sha256"]
    for tag, sha in freezer.items():
        if digest((DATA / (tag + ".json")).read_bytes()) != sha:
            raise ValueError("Frozen specification mismatch: " + tag)
    period = "early" if era == "extension" else era
    one = json.loads((DATA / ("durable_" + period + "_rule.json")).read_text())
    two = json.loads((DATA / ("durable_pair_" + period + "_rule.json")).read_text())
    return one, two


def month_job(arg):
    root, m, end, band = arg
    return m, month_panel(root, m, end, calibration_band=band)


def market_panels(root, sp, jobs, progress):
    from concurrent.futures import ProcessPoolExecutor, as_completed

    dates = months(sp[0], sp[1])
    parts = {}
    with progress.stage(
        "TAIFEX | livres et SABR " + sp[0] + "–" + sp[1], len(dates)
    ) as up:
        if jobs == 1:
            for i, m in enumerate(dates, 1):
                _, parts[m] = month_job((root, m, sp[1], sp[2]))
                up(i, m)
        else:
            with ProcessPoolExecutor(max_workers=jobs) as pool:
                fut = [pool.submit(month_job, (root, m, sp[1], sp[2])) for m in dates]
                for i, v in enumerate(as_completed(fut), 1):
                    m, parts[m] = v.result()
                    up(i, m)
    return [r for m in dates for r in parts[m]]


def download(root, sp, modern, jobs, progress):
    wanted = set()
    for a, b, _ in sp:
        wanted |= sources_for(months(a, b))
    if modern:
        wanted |= {"opt_202612.csv", "fut_202612.csv"}
    hashes = json.loads((DATA / "durable_sources.json").read_text())
    return fetch(root, wanted, jobs, progress, manifest=hashes)


def choose_fit(era, frames, pairs, refit, progress, out):
    rule, r2 = pins(era)
    period = rule["era"]
    calibrated_pairs = take(pairs, ~pairs["held"])
    check_development(calibrated_pairs, period, "pair")
    if refit:
        m, single_estimator = select_model(frames, period, progress)
        p, pair_estimator = select_pair(pairs, period, progress)
        for new, old in [(m, rule), (p, r2)]:
            if new["names"] != old["names"] or not np.allclose(
                new["weights"], old["weights"], atol=1e-9
            ):
                raise ValueError("Selection differs from development freeze")
        if m["input_sha256"] != rule["input_sha256"]:
            from .durable_fit import rows

            check_development(rows(frames, False), period, "single")
        if p["benchmark"] != r2["benchmark"]:
            raise ValueError("Two-leg reference differs from freeze")
        save_json(out / "refit.json", dict(single=m, pair=p))
    else:
        with progress.stage(
            "TXO | ajustement sur les données de développement", 2
        ) as up:
            single_estimator = frozen_fit(frames, rule)
            up(1, "un future")
            names = list(
                dict.fromkeys(
                    [*r2["names"], r2["benchmark"], "b-vega-1-0", "b-gamma-1-0"]
                )
            )
            pair_estimator = PairHedge(calibrated_pairs, names)
            up(2, "future et option")
    return single_estimator, pair_estimator, rule, r2


def partition(d, mask):
    return take(d, mask) if d is not None and mask.any() else None


def temporal(d, a, z):
    return (d["date"] >= a) & (d["date"] < z)


def sums(d, ref):
    if d is None:
        return []
    dates, inv = np.unique(d["date"], return_inverse=True)
    return [
        [str(day), int(n), float(a), float(b)]
        for day, n, a, b in zip(
            dates,
            np.bincount(inv),
            np.bincount(inv, weights=d["e_model"] ** 2),
            np.bincount(inv, weights=d["e_" + ref] ** 2),
        )
    ]


def wide_only_dates(panel):
    known = set()
    for d, _, _, _ in panel:
        for ser in np.unique(d.series):
            g = d.series == ser
            if ((~d.held) & g & (abs(np.log(d.k / d.f)) <= 0.06)).sum() >= 8:
                known.add(d.date)
                break
    return known


def reports(era, one, pair, counts, actual_core, progress):
    res = {}
    checks = {}
    strict_dates = set(actual_core)
    with progress.stage(
        "TXO | RMSE, frais, bootstrap et années", len(WINDOWS[era])
    ) as up:
        for i, (name, (a, z)) in enumerate(WINDOWS[era].items(), 1):
            r1, r2, c = one, pair, counts
            if era == "extension" and name.startswith("new_dates"):

                def choose(d):
                    return partition(d, ~np.isin(d["date"], actual_core))

                r1, r2 = choose(one), choose(pair)
                c = [r for r in counts if r["date"] not in strict_dates]
            elif name == "new_expiries":
                r1, r2 = (
                    partition(one, ~one["strict"]),
                    partition(pair, ~pair["strict"]),
                )
                c = []
            strict = name == "new_strict"
            s = summary(
                r1,
                r2,
                c,
                a,
                z,
                name in ("new_two_years", "six_years", "new_dates", "all_extended"),
                strict,
            )
            if name == "new_expiries":
                s["coverage"] = {"eligible": s["single"]["n"], "paired": s["pair"]["n"]}
            res[name] = s

            def sample(d):
                if d is None:
                    return None
                m = temporal(d, a, z)
                if strict:
                    m &= d["strict"]
                return partition(d, m)

            checks[name] = {
                "single": sums(sample(r1), "bartlett"),
                "pair": sums(sample(r2), "bartlett_pair"),
            }
            up(i, name)
    return res, checks


def experiment(era, panel, ntrain, root, out, device, progress, refit=False):
    out.mkdir(parents=True, exist_ok=True)
    all_frames = []
    exit_audit = OriginalExits() if era == "modern" else None
    pairs, counts = build_pairs(
        panel, root, device, progress, frames_out=all_frames, exit_audit=exit_audit
    )
    cutoff = "20031231" if era in ("early", "extension") else "20181231"
    development = take(pairs, pairs["date"] <= cutoff)
    est, pest, rule, pair_rule = choose_fit(
        era, all_frames[:ntrain], development, refit, progress, out
    )
    with progress.stage("TXO | application des coefficients figés", 2) as up:
        one = single_ledger(panel, all_frames, est, rule)
        up(1, "un future")
        pair = pair_ledger(pairs, pest, pair_rule)
        up(2, "future et option")
    training = None
    if era != "extension":
        a = single_ledger(panel[:ntrain], all_frames[:ntrain], est, rule, held=False)
        b = pair_ledger(development, pest, pair_rule, held=False)
        training = summary(a, b, [], panel[0][0].date, cutoff)
        training["coverage"] = {"scope": "non-reserved fitting contracts"}
    if exit_audit is not None:
        save_json(
            out / "original_exit_metrics.json",
            exit_audit.evaluate(pest, pair_rule, out),
        )
    del all_frames, pairs, development
    finer = []
    pair_input, _ = build_pairs(
        panel, root, device, progress, fine=True, frames_out=finer
    )
    attach_refinement(one, single_ledger(panel, finer, est, rule), "bartlett")
    attach_refinement(pair, pair_ledger(pair_input, pest, pair_rule), "bartlett_pair")
    del finer, pair_input
    write_ledger(out / "single.csv.gz", one)
    write_ledger(out / "pair.csv.gz", pair)
    save_json(out / "counts.json", counts)
    core_days = wide_only_dates(panel)
    if refit and era in ("early", "extension"):
        from .wing import choose_wing

        actual = choose_wing(panel[:ntrain], progress)
        previous = json.loads((DATA / "durable_early_price_rule.json").read_text())
        if any(actual[key] != previous[key] for key in ("width", "weight", "method")):
            raise ValueError("Price rule selection differs from development freeze")
    prices = price_windows(era, panel, ntrain, core_days, progress)
    save_json(out / "prices.json", prices)
    core = np.array(sorted(core_days))
    result, checks = reports(era, one, pair, counts, core, progress)
    if training:
        result = {"training_fit": training, **result}
    save_json(out / "summary.json", result)
    with gzip.open(out / "blocks.json.gz", "wt", encoding="utf-8") as stream:
        json.dump(checks, stream, separators=(",", ":"))
    return result


def verify_published(era, progress):
    with gzip.open(DATA / "durable_published.json.gz", "rt", encoding="utf-8") as f:
        pub = json.load(f)[era]
    result = pub["summary"]
    with progress.stage(
        "Vérification hors ligne des pertes et intervalles publiés", len(pub["blocks"])
    ) as up:
        for i, (k, s) in enumerate(pub["blocks"].items(), 1):
            for tag, records in s.items():
                if not records:
                    continue
                date, n, m, b = zip(*records)
                n = sum(n)
                actual = score(np.array(date), np.sqrt(m), np.sqrt(b), (5,))
                r = result[k][tag]
                if n != r["n"] or not np.allclose(
                    [np.sqrt(sum(m) / n), np.sqrt(sum(b) / n), actual["gain_pct"]],
                    [r["model_rmse_bp"], r["ref_rmse_bp"], r["gain_pct"]],
                    rtol=1e-9,
                    atol=1e-9,
                ):
                    raise ValueError("Mismatch of published RMSE")
                if "5" in actual["ic95"]:
                    np.testing.assert_allclose(
                        actual["ic95"]["5"], r["ic95"]["5"], atol=1e-7
                    )
            up(i, k)
    return result


def run(sample, mode, root, out, backend, jobs, progress, refit=False):
    if not 1 <= jobs <= 32:
        raise ValueError("jobs must be between 1 and 32")
    if refit and mode != "market":
        raise ValueError("--refit requires --mode market")
    eras = ("early", "modern", "extension") if sample == "all" else (sample,)
    root, out = Path(root), Path(out)
    brief = {}
    with threadpool_limits(1):
        for i, era in enumerate(eras, 1):
            run_dir = out / era
            if progress.mode != "off":
                print(
                    f"[{i}/{len(eras)}] {era} | {mode} | {run_dir.resolve()}",
                    file=sys.stderr,
                    flush=True,
                )
            run_dir.mkdir(parents=True, exist_ok=True)
            if mode == "published":
                res = verify_published(era, progress)
                save_json(run_dir / "summary.json", res)
                prices = json.loads((DATA / "durable_price_results.json").read_text())[
                    era
                ]
                save_json(run_dir / "prices.json", prices)
                if era == "modern":
                    save_json(
                        run_dir / "original_exit_metrics.json",
                        json.loads((DATA / "durable_original_exits.json").read_text()),
                    )
            else:
                train, test = specs(era)
                download(root, [*train, *test], era == "modern", jobs, progress)
                ds = [
                    r for sp in train for r in market_panels(root, sp, jobs, progress)
                ]
                ntrain = len(ds)
                ds.extend(
                    r for sp in test for r in market_panels(root, sp, jobs, progress)
                )
                if era == "modern":
                    ds = [v for v in ds if v[0].date < "20261116"] + original_panel(
                        root
                    )
                device = select(backend)
                try:
                    res = experiment(
                        era, ds, ntrain, root, run_dir, device, progress, refit
                    )
                finally:
                    device.close()
            brief[era] = {
                k: {
                    tag: {
                        z: s[tag].get(z) for z in ("n", "sessions", "gain_pct", "ic95")
                    }
                    for tag in ("single", "pair")
                }
                for k, s in res.items()
                if k != "training_fit"
            }
    return brief
