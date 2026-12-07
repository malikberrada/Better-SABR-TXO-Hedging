"""Reproduce the quote-only TXO comparisons and their uncertainty."""

import json
import sys
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits

from .backend import select
from .confirm_eval import save_json
from .confirm_run import original_panel
from .dataio import DATA, digest
from .durable_eval import score, write_ledger
from .durable_fit import take
from .durable_integrity import check_development
from .durable_pair import build_pairs
from .durable_pair_fit import PairHedge, select_pair
from .durable_run import WINDOWS, pins, specs, download, market_panels, wide_only_dates
from .quoted_futures import add_futures
from .quoted import CONVENTIONS, QuoteLedger, attach_fine, daily_totals


def published_file(name):
    path = DATA / name
    expected = json.loads((DATA / "quoted_manifest.json").read_text())
    if digest(path.read_bytes()) != expected[name]:
        raise ValueError("Quote study fingerprint mismatch: " + name)
    return path


def windows(era):
    dates = dict(WINDOWS[era])
    cut = "20181231" if era == "modern" else "20031231"
    if era != "extension":
        first = "20060101" if era == "modern" else "20011201"
        dates.update(training_fit=(first, cut), training_held=(first, cut))
    if era == "modern":
        dates["whole_modern"] = ("20190101", "20261204")
        for y in range(2019, 2027):
            dates["year_" + str(y)] = (f"{y}0101", min(f"{y + 1}0101", "20261204"))
    return dates


def metrics(table, name, blocks):
    mask_name = CONVENTIONS[name][0]
    ncol = {
        "quoted_hedge": "hedge_quotes",
        "quoted_both_options": "both_option_quotes",
        "quoted_portfolio": "full_quotes",
        "two_sided_tx_portfolio": "four_sided_tx",
    }[mask_name]
    use = table[ncol] > 0
    n = int(table[ncol][use].sum())
    if not n:
        return dict(n=0, sessions=0)
    dates = table["date"][use]
    ss = [table[name + "_ss_" + tag][use] for tag in ("model", "bartlett")]
    # Within-session resampling uses sums of squared errors; interval counts cancel in the ratio.
    stats = score(dates, np.sqrt(ss[0]), np.sqrt(ss[1]), blocks=blocks, margin_pct=4.0)
    if "gain_pct" not in stats:
        return dict(n=n, sessions=stats["sessions"], status=stats["status"])
    result = {
        k: stats[k]
        for k in (
            "sessions",
            "gain_pct",
            "winning_sessions",
            "ic95",
            "ic975",
            "leave_one_out_pct",
            "one_sided_centered_bootstrap_p_margin4",
        )
        if k in stats
    }
    result["n"] = n
    fine = []
    for tag, se in zip(("model", "bartlett"), ss):
        result["rmse_" + tag + "_bp"] = float(np.sqrt(se.sum() / n))
        result["mae_" + tag + "_bp"] = float(table[name + "_abs_" + tag][use].sum() / n)
        result["max_" + tag + "_bp"] = float(table[name + "_max_" + tag][use].max())
        fine.append(table[name + "_fine_ss_" + tag][use].sum())
    result["richardson_gain_pct"] = (
        float(100 * (1 - np.sqrt(fine[0] / fine[1]))) if fine[1] > 0 else None
    )
    result["point_above_4"] = result["gain_pct"] > 4.0
    lo = result["ic95"].get("5")
    result["lower_95_above_4"] = bool(lo[0] > 4.0) if lo else None
    return result


def summarize(era, daily, progress):
    available = windows(era)
    out = {}
    with progress.stage(
        "TXO | contrôle des cotations et bootstrap apparié", len(available)
    ) as up:
        for step, (name, (start, end)) in enumerate(available.items(), 1):
            valid = (
                (daily["date"] >= start)
                & (daily["date"] < end)
                & (daily["held"] == (name != "training_fit"))
            )
            if name == "new_strict":
                valid &= daily["strict"]
            if era == "extension" and name.startswith("new_dates"):
                valid &= ~daily["strict_date"]
            if name == "new_expiries":
                valid &= ~daily["strict"]
            d = take(daily, valid)
            coverage = {
                k: int(d[k].sum())
                for k in (
                    "eligible",
                    "selected",
                    "two_sided",
                    "hedge_quotes",
                    "both_option_quotes",
                    "full_quotes",
                    "four_sided_tx",
                )
            }
            coverage["no_opening_choice"] = coverage["eligible"] - coverage["selected"]
            coverage["no_valid_exit_ask"] = (
                coverage["selected"] - coverage["hedge_quotes"]
            )
            coverage["additional_ask_only"] = (
                coverage["hedge_quotes"] - coverage["two_sided"]
            )
            coverage["target_quote_incomplete"] = (
                coverage["hedge_quotes"] - coverage["both_option_quotes"]
            )
            coverage["tx_quote_incomplete"] = (
                coverage["both_option_quotes"] - coverage["full_quotes"]
            )
            row = dict(first_open=start, last_close=end, coverage=coverage)
            for tag in CONVENTIONS:
                row[tag] = metrics(
                    d, tag, (5, 1, 10, 20) if tag == "hedge_quotes" else (5,)
                )
            out[name] = row
            up(step, name)
    return out


def fit_hedge(era, training, progress, refit):
    _, rule = pins(era)
    period = rule["era"]
    tr = take(training, ~training["held"])
    check_development(tr, period, "pair")
    if refit:
        fitted, estimator = select_pair(training, period, progress)
        if (
            fitted["benchmark"] != rule["benchmark"]
            or fitted["names"] != rule["names"]
            or not np.allclose(fitted["weights"], rule["weights"], rtol=0, atol=1e-10)
        ):
            raise ValueError("Different two-instrument rule from the frozen 0.5 model")
    else:
        names = list(
            dict.fromkeys(
                [*rule["names"], rule["benchmark"], "b-vega-1-0", "b-gamma-1-0"]
            )
        )
        with progress.stage(
            "TXO | calibrage des quantités figées sur le développement", 1
        ) as up:
            estimator = PairHedge(tr, names)
            up(1, period)
    return estimator, rule


def market(era, panel, root, out, backend, progress, refit=False):
    out.mkdir(parents=True, exist_ok=True)
    cutoff = "20181231" if era == "modern" else "20031231"
    normal = QuoteLedger(cutoff)
    pairs, _ = build_pairs(panel, root, backend, progress, quote_audit=normal)
    training = take(pairs, pairs["date"] <= cutoff)
    estimator, rule = fit_hedge(era, training, progress, refit)
    del pairs, training
    marked = normal.evaluate(estimator, rule)
    refined = QuoteLedger(cutoff)
    build_pairs(panel, root, backend, progress, fine=True, quote_audit=refined)
    fine = refined.evaluate(estimator, rule)
    attach_fine(marked, fine)
    del fine
    add_futures(marked, panel, root, progress)
    with progress.stage(
        "TXO | registres aux prix affichés et pertes quotidiennes", 2
    ) as up:
        write_ledger(out / "hedge_bid_ask.csv.gz", take(marked, marked["quoted_hedge"]))
        up(1, "aller-retour au bid et à l’ask")
        daily = daily_totals(panel, marked, cutoff)
        daily["strict_date"] = np.isin(daily["date"], sorted(wide_only_dates(panel)))
        np.savez_compressed(out / "daily.npz", **daily)
        up(2, "pertes et couverture de l’échantillon")
    summary = summarize(era, daily, progress)
    save_json(out / "summary.json", summary)
    return summary


def run(sample, mode, root, out, backend, jobs, progress, refit=False):
    if not 1 <= jobs <= 32:
        raise ValueError("jobs must be between 1 and 32")
    if mode == "published" and refit:
        raise ValueError("--refit requires --mode market")
    published_file("quoted_protocol.json")
    root, out = Path(root), Path(out)
    eras = ("early", "modern", "extension") if sample == "all" else (sample,)
    reports = {}
    with threadpool_limits(1):
        for i, era in enumerate(eras, 1):
            directory = out / era
            directory.mkdir(parents=True, exist_ok=True)
            if progress.mode != "off":
                print(
                    f"[{i}/{len(eras)}] {era} | {mode} | {directory.resolve()}",
                    file=sys.stderr,
                    flush=True,
                )
            if mode == "published":
                with np.load(
                    published_file("quoted_daily_" + era + ".npz"), allow_pickle=False
                ) as archive:
                    daily = {key: archive[key] for key in archive.files}
                result = summarize(era, daily, progress)
                save_json(directory / "summary.json", result)
            else:
                train, test = specs(era)
                download(root, [*train, *test], era == "modern", jobs, progress)
                panel = [
                    d
                    for period in (*train, *test)
                    for d in market_panels(root, period, jobs, progress)
                ]
                if era == "modern":
                    panel = [
                        r for r in panel if r[0].date < "20261116"
                    ] + original_panel(root)
                device = select(backend)
                try:
                    result = market(
                        era, panel, root, directory, device, progress, refit
                    )
                finally:
                    device.close()
            adjusted, previous = {}, {}
            if era == "modern":
                from .quoted_fit import run as fit_costs

                ledger = (
                    directory / "hedge_bid_ask.csv.gz" if mode == "market" else None
                )
                adjusted, previous = fit_costs(ledger, directory / "adjusted", progress)
            reports[era] = {}
            for name, period in result.items():
                comparisons = {k: period[k] for k in ("hedge_quotes", "full_quotes")}
                if name in adjusted:
                    comparisons["adjusted_full_quotes"] = adjusted[name]
                    comparisons["adjusted_vs_prior_bartlett"] = previous[name]
                reports[era][name] = {
                    label: {
                        k: stats.get(k)
                        for k in ("n", "gain_pct", "point_above_4", "lower_95_above_4")
                    }
                    for label, stats in comparisons.items()
                }
    return reports
