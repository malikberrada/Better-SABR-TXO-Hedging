"""Paired predictions, RMSE and temporal block uncertainty for a frozen hedge."""

import csv
import gzip
import json
from pathlib import Path

import numpy as np

from . import benchmark
from .confirm_data import logical_baseline
from .confirm_model import (
    ClosingState,
    hedge_basis,
    hedge_coefficients,
    horizon_hedge,
    pnl_error,
)
from .dataio import DATA, atomic
from .overlay import book

BUMP = {"1": 1.0, "half": 0.5, "quarter": 0.25}


def save_json(path, record):
    atomic(path, (json.dumps(record, indent=2, allow_nan=False) + "\n").encode())


def projected(d, b, pars, state, rule, backend):
    coeff = hedge_coefficients(rule["hedge"], state)
    black, x = hedge_basis(d, b, pars, state, backend, scenarios=np.any(coeff[34:38]))
    return horizon_hedge(d.c, black, x, coeff, backend)


def bump_predictions(d, params, bump):
    out = np.empty((len(d.k), 3))
    for ser, par in params.items():
        m = d.series == ser
        out[m] = np.column_stack(
            benchmark.predict(
                d.f[m][0], d.k[m], d.t[m][0] / 365.0, d.c[m], 0.5, par, bump
            )
        )
    return out


def daily_score(d, prices, hedges, mask, extra):
    valid = mask & np.isfinite(d.change + d.future_move)
    data = {"date": d.date, "price_n": int(mask.sum()), "hedge_n": int(valid.sum())}
    qr = mask & np.isfinite(d.bid + d.ask) & (d.bid > 0) & (d.bid <= d.ask)
    data["two_sided"] = int(qr.sum())
    for tag, p in prices.items():
        error = (p[mask] - d.p[mask]) / d.f[mask] * 1e4
        data["price_se_" + tag] = float(error @ error)
        data["price_ae_" + tag] = float(np.abs(error).sum())
        data["inside_" + tag] = int(((p[qr] >= d.bid[qr]) & (p[qr] <= d.ask[qr])).sum())
    for tag, h in hedges.items():
        err = pnl_error(d, h[valid], valid)
        data["hedge_se_" + tag] = float(err @ err)
    data.update(extra)
    return data


def write_contracts(
    writer, d, mask, pmodel, hedges, baseline, wing_prices, closing_prices
):
    for j in np.flatnonzero(mask):
        writer.writerow(
            [
                d.date,
                d.series[j],
                int(d.t[j]),
                d.k[j],
                d.c[j],
                d.f[j],
                d.front,
                d.p[j],
                d.change[j],
                d.future_move,
                d.bid[j],
                d.ask[j],
                pmodel[j],
                baseline[j, 0],
                hedges["model"][j],
                hedges["classic"][j],
                hedges["bartlett"][j],
                hedges["model_quarter"][j],
                hedges["bartlett_quarter"][j],
                "" if wing_prices is None else wing_prices[j],
                "" if closing_prices is None else closing_prices[j],
            ]
        )


def evaluate(
    panel,
    warm,
    rule,
    progress,
    backend,
    output=None,
    held=True,
    full=True,
    tag="TXO",
    alternate=True,
    wing=None,
):
    hist = ClosingState()
    for d, _, _, fut in warm:
        hist.update(d, fut)
    rows = []
    ledger = None
    if output:
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        ledger = gzip.open(output, "wt", encoding="utf-8", newline="")
    try:
        if ledger:
            wr = csv.writer(ledger)
            wr.writerow(
                [
                    "date",
                    "series",
                    "days",
                    "strike",
                    "side",
                    "forward",
                    "tx",
                    "market",
                    "option_change",
                    "tx_change",
                    "bid",
                    "ask",
                    "model_price",
                    "sabr_price",
                    "model_hedge",
                    "classic",
                    "bartlett",
                    "model_quarter",
                    "bartlett_quarter",
                    "wing_price",
                    "closing_price",
                ]
            )
        with progress.stage(
            tag + " | prix, couvertures et contrôle numérique", len(panel)
        ) as up:
            for i, (d, b, pars, fut) in enumerate(panel):
                state = hist.update(d, fut)
                mask = d.held if held else ~d.held
                pb = rule["price"]
                surface = book(d, b[:, 0], b[:, 0], pb["width"], pb["weight"], 0.0)
                model = surface.quote(d.f, d.k, d.t, d.c)
                prices = {"model": model, "sabr": b[:, 0]}
                wing_prices = None
                if wing:
                    from .wing import closing_book, wing_book

                    curve = wing_book(
                        d, pars, wing["width"], wing["weight"], wing["method"]
                    )
                    wing_prices = curve.quote(d.f, d.k, d.t, d.c)
                    prices["wing"] = wing_prices
                    joint = closing_book(d, pars, wing)
                    prices["closing"] = joint.quote(d.f, d.k, d.t, d.c)
                h = projected(d, b, pars, state, rule, backend)
                hedges = {"model": h, "bartlett": b[:, 2], "classic": b[:, 1]}
                if full:
                    refined = {}
                    for key, bump in list(BUMP.items())[1:]:
                        values = bump_predictions(d, pars, bump)
                        refined[key] = values
                        hedges["model_" + key] = projected(
                            d, values, pars, state, rule, backend
                        )
                        hedges["bartlett_" + key] = values[:, 2]
                    richardson = (4.0 * refined["quarter"] - refined["half"]) / 3.0
                    hedges["model_richardson"] = projected(
                        d, richardson, pars, state, rule, backend
                    )
                    hedges["bartlett_richardson"] = richardson[:, 2]
                if full and alternate:
                    for tag_beta, beta in [("zero", 0.0), ("one", 1.0)]:
                        result, _ = logical_baseline(d, beta)
                        hedges["bartlett_beta_" + tag_beta] = result[:, 2]
                        prices["sabr_beta_" + tag_beta] = result[:, 0]
                extra = {}
                if full:
                    for name in ["model", "bartlett"]:
                        extra["max_change_" + name] = float(
                            np.max(
                                abs(
                                    hedges[name][mask]
                                    - hedges[name + "_richardson"][mask]
                                )
                            )
                        )
                rows.append(daily_score(d, prices, hedges, mask, extra))
                if ledger:
                    write_contracts(
                        wr,
                        d,
                        mask,
                        model,
                        hedges,
                        b,
                        wing_prices,
                        prices.get("closing"),
                    )
                up(i + 1, d.date + " | " + str(int(mask.sum())) + " options")
    finally:
        if ledger:
            ledger.close()
    return rows


def gain(s, q):
    return 100.0 * (1.0 - np.sqrt(s / q))


def inference(rows, kind, ref, model, lengths, draws, seed):
    ns = np.array([r[kind + "_n"] for r in rows])
    use = ns > 0
    n = ns[use]
    a = np.array([r[kind + "_se_" + model] for r in rows])[use]
    b = np.array([r[kind + "_se_" + ref] for r in rows])[use]
    N = len(n)
    if not N or b.sum() <= 0:
        raise ValueError("No valid paired benchmark errors")
    base = dict(
        n=int(n.sum()),
        sessions=N,
        model_rmse_bp=float(np.sqrt(a.sum() / n.sum())),
        reference_rmse_bp=float(np.sqrt(b.sum() / n.sum())),
        gain_pct=float(gain(a.sum(), b.sum())),
        winning_sessions=int((a < b).sum()),
    )
    if N > 1:
        loo = gain(a.sum() - a, b.sum() - b)
        base["leave_one_out_pct"] = [float(loo.min()), float(loo.max())]
        dates = np.array([r["date"] for r in rows])[use]
        base["worst_omission_date"] = str(dates[np.argmin(loo)])
    intervals = {}
    for length in lengths:
        # For a very short panel a block as long as the panel reproduces the same sum.
        if length >= N:
            continue
        rng = np.random.default_rng(seed)
        chunks = []
        for start in range(0, draws, 200):
            starts = rng.integers(
                0, N, (min(200, draws - start), (N + length - 1) // length)
            )
            idx = ((starts[:, :, None] + np.arange(length)) % N).reshape(
                len(starts), -1
            )[:, :N]
            den = b[idx].sum(axis=1)
            if np.any(den <= 0):
                raise ArithmeticError("Resampled reference error is zero")
            chunks.append(gain(a[idx].sum(axis=1), den))
        intervals[str(length)] = np.quantile(
            np.concatenate(chunks), [0.025, 0.975]
        ).tolist()
    base["paired_95_pct"] = intervals
    return base


def summarize(rows, bootstrap=True):
    protocol = json.loads((DATA / "confirmation_protocol.json").read_text())
    boot = protocol["bootstrap"]
    lengths = (
        [boot["primary_length"], *boot["sensitivity_lengths"]] if bootstrap else []
    )

    def score(kind, ref, model, ci=True):
        return inference(
            rows, kind, ref, model, lengths if ci else [], boot["draws"], boot["seed"]
        )

    main = score("hedge", "bartlett", "model")
    q = sum(r["two_sided"] for r in rows)
    res = dict(
        first=rows[0]["date"],
        last=rows[-1]["date"],
        hedge_vs_bartlett=main,
        hedge_vs_classic=score("hedge", "classic", "model", False),
        price_vs_sabr=score("price", "sabr", "model"),
        two_sided=dict(
            n=q,
            model=sum(r["inside_model"] for r in rows),
            sabr=sum(r["inside_sabr"] for r in rows),
        ),
    )
    for model in ("model", "sabr"):
        res["price_vs_sabr"]["mae_" + model + "_bp"] = (
            sum(r["price_ae_" + model] for r in rows) / res["price_vs_sabr"]["n"]
        )
    if "price_se_wing" in rows[0]:
        res["wing_price_vs_sabr"] = score("price", "sabr", "wing")
        res["wing_price_vs_sabr"]["mae_wing_bp"] = (
            sum(r["price_ae_wing"] for r in rows) / res["wing_price_vs_sabr"]["n"]
        )
        res["two_sided"]["wing"] = sum(r["inside_wing"] for r in rows)
    if "price_se_closing" in rows[0]:
        res["closing_price_vs_sabr"] = score("price", "sabr", "closing")
        res["closing_price_vs_sabr"]["mae_closing_bp"] = (
            sum(r["price_ae_closing"] for r in rows) / res["closing_price_vs_sabr"]["n"]
        )
        res["two_sided"]["closing"] = sum(r["inside_closing"] for r in rows)
    if "hedge_se_model_quarter" in rows[0]:
        res["refinement"] = {
            k: score("hedge", "bartlett_" + k, "model_" + k, False)
            for k in ("half", "quarter", "richardson")
        }
        res["max_abs_change_hedge"] = {
            model: max(r["max_change_" + model] for r in rows)
            for model in ("model", "bartlett")
        }
    if "hedge_se_bartlett_beta_one" in rows[0]:
        res["alternative_betas"] = {
            k: dict(
                hedge=score("hedge", "bartlett_beta_" + k, "model", False),
                price=score("price", "sabr_beta_" + k, "model", False),
            )
            for k in ("zero", "one")
        }
    return res
