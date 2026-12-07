"""Comparaison rétrospective TXO entre Better-SABR 0.10.0 et le delta SABR classique.

Usage dans le projet extrait
    python comparer_sabr_classique.py --out verification_010/sabr_classique.json

Les chaînes TXO embarquées fournissent les dates d'ouverture et de liquidation.
La comparaison utilise les exécutions et les frais du registre 0.10.0, un bêta
SABR de 0,5 et la même option de couverture dans le test delta-véga. Les
intervalles descriptifs utilisent des blocs circulaires de cinq séances.
"""
import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from reproduire import ROOT, integrity


def load_market(root):
    from sabrcurve.confirm_data import logical_baseline
    from sabrcurve.durable_pair import greeks
    from sabrcurve.market import prepare

    data = root / "reference" / "sabrcurve" / "data"
    with gzip.open(data / "options.csv.gz", "rt", encoding="utf-8", newline="") as stream:
        options = list(csv.DictReader(stream))
    with (data / "futures.csv").open(encoding="utf-8", newline="") as stream:
        futures = list(csv.DictReader(stream))
    expiries = {r["series"]: r["expiry"] for r in options}
    if any(r["expiry"] != expiries[r["series"]] for r in options):
        raise ValueError("Échéances incohérentes dans les cotations.")

    lookup = {}
    for day in prepare(options, futures, expiries):
        predictions, params = logical_baseline(day, beta=0.5)
        vega, _ = greeks(day, params, fine=False)
        for i, (series, strike, side) in enumerate(zip(day.series, day.k, day.c)):
            key = (int(day.date), str(series), float(strike), int(side))
            lookup[key] = (predictions[i, 1], vega[i], day.f[i], day.held[i])
    return lookup, np.unique([int(r["date"]) for r in options])


def leg_greeks(trades, lookup, prefix):
    keys = zip(trades["date"], trades["series"], trades[prefix + "strike"], trades[prefix + "side"])
    return np.array([lookup[int(dt), str(series), float(strike), int(side)] for dt, series, strike, side in keys])


def summarize(dates, model_errors, control_errors):
    valid = np.isfinite(control_errors)
    errors = np.column_stack((model_errors[valid], control_errors[valid]))
    sessions, group = np.unique(dates[valid], return_inverse=True)
    ns = len(sessions)
    sums = np.zeros((ns, 2))
    np.add.at(sums, group, errors ** 2)
    rmse = np.sqrt(sums.sum(axis=0) / len(errors))
    rng = np.random.default_rng(73091)
    starts = rng.integers(ns, size=(10000, (ns + 4) // 5, 1))
    draws = ((starts + np.arange(5)) % ns).reshape(10000, -1)[:, :ns]
    ss = sums[draws].sum(axis=1)
    gains = 100 * (1 - np.sqrt(ss[:, 0] / ss[:, 1]))
    return {
        "couvertures_appariees": len(errors),
        "seances_ouverture": ns,
        "rmse_modele_pb": float(rmse[0]),
        "rmse_controle_pb": float(rmse[1]),
        "gain_pct": float(100 * (1 - rmse[0] / rmse[1])),
        "ic_95_pct": np.quantile(gains, [0.025, 0.975]).tolist(),
    }


def compare(root, horizon, lookup, calendar):
    from cashflows import portfolio_error

    with np.load(root / "evidence" / f"trades_{horizon}.npz", allow_pickle=False) as raw:
        keep = np.isin(raw["date"].astype(int), calendar) & np.isin(raw["exit"].astype(int), calendar)
        d = {key: raw[key][keep] for key in raw.files}
    target = leg_greeks(d, lookup, "")
    hedge = leg_greeks(d, lookup, "hedge_")
    for leg, held in ((target, 1), (hedge, 0)):
        np.testing.assert_allclose(leg[:, 2], d["forward"], rtol=0, atol=1e-4)
        np.testing.assert_array_equal(leg[:, 3], np.full(len(leg), held))
    if not np.isfinite(target).all() or not np.isfinite(hedge).all() or np.any(hedge[:, 1] <= 0):
        raise ValueError("Sensibilités invalides sur les observations appariées.")

    def error(h, q):
        return portfolio_error(d, h, q)

    def delta_for(q):
        direction = d["orientation"]
        net_delta = target[:, 0] - q * hedge[:, 0]
        return direction * np.clip(direction * net_delta, 0, 3)

    np.testing.assert_allclose(error(d["h"], d["q"]), d["error"], rtol=0, atol=1e-8)
    q_vega = np.clip(target[:, 1] / hedge[:, 1], 0, 2)
    controls = {
        "sabr_classique_delta_vega": error(delta_for(q_vega), q_vega),
        "sabr_classique_meme_quantite_options": error(delta_for(d["q"]), d["q"]),
        "sabr_classique_future_seul": error(np.clip(target[:, 0], -3, 3), 0),
    }
    return {
        "premiere_ouverture": int(d["date"].min()),
        "derniere_sortie": int(d["exit"].max()),
        "observations_avec_deux_dates_dans_les_chaines": len(d["date"]),
        "controles": {key: summarize(d["date"], d["error"], errors) for key, errors in controls.items()},
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Fichier JSON des résultats")
    args = parser.parse_args(argv)
    integrity()
    with threadpool_limits(1):
        lookup, calendar = load_market(ROOT)
        results = {h: compare(ROOT, h, lookup, calendar) for h in (1, 2)}
    output = json.dumps(results, indent=2, ensure_ascii=False, allow_nan=False)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
