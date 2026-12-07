"""Fit the two hedges' trade sizes to quoted round-trip costs on pre-2019 data."""

import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np
from scipy.optimize import lsq_linear
from threadpoolctl import threadpool_limits

from .confirm_eval import save_json
from .durable_eval import write_ledger
from .durable_fit import take
from .progress import Progress
from .quoted import option_fee
from .quoted_futures import tx_cashflow
from .quoted_study import metrics, published_file, windows

CUTOFF = "20181231"
KEYS = ("date", "close_date", "series", "strike", "side", "held")
QUOTES = (
    "forward",
    "hedge_bid_open",
    "hedge_ask_open",
    "hedge_ask_close",
    "target_ask_open",
    "target_bid_close",
    "tx_bid_open",
    "tx_ask_open",
    "tx_bid_close",
    "tx_ask_close",
)
POSITIONS = [
    prefix + key + method
    for prefix in ("", "fine_")
    for method in ("model", "bartlett")
    for key in ("h_", "q_", "e_full_")
]


def read_ledger(path, progress):
    values = {key: [] for key in (*KEYS, *QUOTES, *POSITIONS)}
    with path.open("rb") as source, gzip.open(source, "rt", newline="") as stream:
        with progress.stage(
            "TXO | lecture du registre de marché", path.stat().st_size
        ) as up:
            for i, row in enumerate(csv.DictReader(stream)):
                if row["quoted_portfolio"] != "True":
                    continue
                for key in values:
                    values[key].append(row[key])
                if i % 1024 == 0:
                    up(source.tell(), row["date"])
    if not values["date"]:
        raise ValueError("No fully quoted transactions")
    d = {
        key: np.asarray(val, dtype=str if key in KEYS else float)
        for key, val in values.items()
    }
    d["held"] = d["held"] == "True"
    return d


def cost_weights(bid, ask):
    """Opening spread only. Weight interpolates continuously between narrow and wide."""
    spread = 2 * (ask - bid) / (bid + ask)
    if not np.all(np.isfinite(spread) & (bid > 0) & (ask >= bid)):
        raise ValueError("Missing or crossed opening hedge quote")
    weight = spread / (spread + 0.04)
    return np.column_stack((1 - weight, weight))


def fit_columns(X, target):
    """Bounded ridge objective. The diagonal scales the penalty to each column."""
    penalty = np.sqrt(0.01 * np.sum(X**2, axis=0))
    design = np.vstack((X, np.diag(penalty)))
    response = np.concatenate((-target, penalty))
    fit = lsq_linear(design, response, bounds=(0.25, 1.0), tol=1e-12)
    if not fit.success:
        raise RuntimeError("Exposure fit did not converge: " + fit.message)
    return fit.x


def development(rows):
    return (
        (~rows["held"]) & (rows["date"] >= "20060101") & (rows["close_date"] <= CUTOFF)
    )


def apply_experiment(rows, progress):
    train = development(rows)
    if not train.any():
        raise ValueError("Modern development trades closing by 2018-12-31 required")
    scale = 10000.0 / rows["forward"]
    buy, sell = rows["target_ask_open"], rows["target_bid_close"]
    target = (sell - buy - option_fee(buy, sell)) * scale
    bid, ask = rows["hedge_bid_open"], rows["hedge_ask_close"]
    option = (bid - ask - option_fee(bid, ask)) * scale
    b0, a0, b1, a1 = (
        rows[k] for k in ("tx_bid_open", "tx_ask_open", "tx_bid_close", "tx_ask_close")
    )
    weights = cost_weights(bid, rows["hedge_ask_open"])
    result = {k: rows[k] for k in KEYS}
    for prefix in ("", "fine_"):
        result[prefix + "e_prior_bartlett"] = rows[prefix + "e_full_bartlett"]
    fitted = {
        "training_n": int(train.sum()),
        "last_training_close": str(max(rows["close_date"][train])),
        "first_training_open": str(min(rows["date"][train])),
        "cutoff": CUTOFF,
        "coefficient_order": ["TX narrow", "TX wide", "TXO narrow", "TXO wide"],
    }
    with progress.stage("TXO | ajustement des quantités et contrôle des flux", 4) as up:
        step = 0
        for method in ("model", "bartlett"):
            for prefix in ("", "fine_"):
                h, q = rows[prefix + "h_" + method], rows[prefix + "q_" + method]
                tx = tx_cashflow(h, b0, a0, b1, a1) * scale
                X = np.column_stack(
                    (weights * tx[:, None], weights * (q * option)[:, None])
                )
                np.testing.assert_allclose(
                    target + X.sum(axis=1),
                    rows[prefix + "e_full_" + method],
                    rtol=1e-8,
                    atol=1e-8,
                )
                if not prefix:
                    coef = fit_columns(X[train], target[train])
                    fitted[method] = coef.tolist()
                hh = h * (weights @ coef[:2])
                qq = q * (weights @ coef[2:])
                error = target + tx_cashflow(hh, b0, a0, b1, a1) * scale + qq * option
                np.testing.assert_allclose(
                    error, target + X @ coef, rtol=1e-8, atol=1e-8
                )
                result[prefix + "h_" + method] = hh
                result[prefix + "q_" + method] = qq
                result[prefix + "e_" + method] = error
                step += 1
                up(step, (prefix or "standard ") + method)
    return result, fitted


def aggregate(rows):
    code = rows["date"].astype(np.int64) * 2 + rows["held"]
    ids, inverse = np.unique(code, return_inverse=True)
    daily = dict(
        date=(ids // 2).astype(str), held=ids % 2 == 1, full_quotes=np.bincount(inverse)
    )
    for method in ("model", "bartlett", "prior_bartlett"):
        for prefix in ("", "fine_"):
            e = rows[prefix + "e_" + method]
            daily["full_quotes_" + prefix + "ss_" + method] = np.bincount(
                inverse, weights=e**2
            )
        e = rows["e_" + method]
        daily["full_quotes_abs_" + method] = np.bincount(inverse, weights=abs(e))
        mx = np.zeros(len(ids))
        np.maximum.at(mx, inverse, abs(e))
        daily["full_quotes_max_" + method] = mx
    return daily


def report(daily, progress, label="TXO | modèle et Bartlett ajustés"):
    result = {}
    periods = windows("modern")
    with progress.stage(label, len(periods)) as up:
        for n, (name, (a, b)) in enumerate(periods.items(), 1):
            use = (
                (daily["date"] >= a)
                & (daily["date"] < b)
                & (daily["held"] == (name != "training_fit"))
            )
            result[name] = metrics(take(daily, use), "full_quotes", (5,))
            up(n, name)
    return result


def run(ledger, out, progress):
    out.mkdir(parents=True, exist_ok=True)
    if ledger is None:
        with np.load(
            published_file("quoted_cost_fit_daily.npz"), allow_pickle=False
        ) as z:
            daily = {k: z[k] for k in z.files}
        fit = json.loads(
            published_file("quoted_cost_fit_coefficients.json").read_text()
        )
    else:
        rows, fit = apply_experiment(read_ledger(ledger, progress), progress)
        with progress.stage("TXO | registre des quantités ajustées", 2) as up:
            write_ledger(out / "adjusted.csv.gz", rows)
            up(1)
            daily = aggregate(rows)
            np.savez_compressed(out / "daily.npz", **daily)
            up(2)
    save_json(out / "coefficients.json", fit)
    result = report(daily, progress)
    save_json(out / "summary.json", result)
    prior = {
        k.removesuffix("_prior_bartlett") + "_bartlett": v
        for k, v in daily.items()
        if k.endswith("_prior_bartlett")
    }
    historical = report(
        daily | prior, progress, "TXO | modèle ajusté et Bartlett historique"
    )
    save_json(out / "against_previous_bartlett.json", historical)
    return result, historical


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ledger",
        type=Path,
        help="modern/hedge_bid_ask.csv.gz. Omit for the published daily evidence.",
    )
    parser.add_argument("--out", type=Path, default=Path("sabr-quoted-fit"))
    parser.add_argument(
        "--progress", choices=("auto", "always", "plain", "off"), default="auto"
    )
    args = parser.parse_args()
    with threadpool_limits(1):
        rows, previous = run(args.ledger, args.out, Progress(args.progress))
    print(
        json.dumps(
            {
                n: {
                    "both_adjusted_gain_pct": rows[n]["gain_pct"],
                    "against_prior_bartlett_gain_pct": previous[n]["gain_pct"],
                }
                for n in ("training_fit", "six_years", "original", "whole_modern")
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
