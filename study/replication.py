"""Recompute the frozen TXO hedging comparisons and check the published table."""
import argparse
import csv
import json
import math
from pathlib import Path

from reproduire import ROOT, main as replay_published
from comparer_sabr_classique import compare, load_market
from threadpoolctl import threadpool_limits


CONTROL_NAMES = {
    "sabr_classique_delta_vega": "SABR delta-vega",
    "sabr_classique_meme_quantite_options": "SABR delta, model option quantity",
    "sabr_classique_future_seul": "SABR delta, futures only",
}
FIELDS = ("benchmark", "sessions_held", "first_open", "last_exit", "trades",
          "opening_sessions", "model_rmse_bp", "benchmark_rmse_bp", "gain_pct",
          "ci_low_pct", "ci_high_pct", "bartlett_variants_beaten")


def benchmark_rows(bartlett, sabr, result_dir, last_exit):
    for horizon in ("1", "2"):
        primary = bartlett[horizon]["primary"]
        with (result_dir / f"bartlett_{horizon}.csv").open(newline="", encoding="utf-8") as stream:
            ranked = list(csv.DictReader(stream))
        if len(ranked) != 123 or len({r["rule"] for r in ranked}) != 123:
            raise ValueError("Expected the complete Bartlett family")
        wins = sum(float(r["primary_gain_pct"]) > 0 for r in ranked)
        yield ("Best of 123 Bartlett", horizon, primary["first_open"], last_exit[horizon],
               primary["trades"], primary["sessions"], primary["rmse"], primary["best"],
               primary["gain"], primary["low"], primary["high"], wins)
        sample = sabr[horizon]
        for key, name in CONTROL_NAMES.items():
            control = sample["controles"][key]
            yield (name, horizon, sample["premiere_ouverture"], sample["derniere_sortie"],
                   control["couvertures_appariees"], control["seances_ouverture"],
                   control["rmse_modele_pb"], control["rmse_controle_pb"], control["gain_pct"],
                   *control["ic_95_pct"], "")


def check_table(rows, reference):
    with reference.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        if tuple(next(reader)) != FIELDS:
            raise ValueError("Benchmark table headers differ")
        for actual, expected in zip(rows, reader, strict=True):
            for field, a, e in zip(FIELDS, actual, expected, strict=True):
                if field.endswith(("_bp", "_pct")):
                    matches = math.isclose(float(a), float(e), abs_tol=5e-6, rel_tol=0)
                else:
                    matches = str(a) == e
                if not matches:
                    raise ValueError(f"{actual[0]}, horizon {actual[1]}, {field}: got {a}, expected {e}")


def main(argv=None):
    import numpy as np

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=Path("reproduction"), type=Path, help="Directory for regenerated results")
    out = parser.parse_args(argv).out.resolve()
    reference = ROOT / "results" / "benchmarks.csv"
    if out == reference.parent.resolve() or out.is_relative_to(ROOT / "evidence"):
        parser.error("Choose a separate output directory for regenerated results")
    replay_published(["publie", "--out", str(out)])
    result_dir = out / "resultats"
    bartlett = json.loads((result_dir / "resultats.json").read_bytes())
    with threadpool_limits(1):
        lookup, calendar = load_market(ROOT)
        sabr = {str(h): compare(ROOT, h, lookup, calendar) for h in (1, 2)}
    (out / "sabr_classique.json").write_text(
        json.dumps(sabr, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    last_exit = {}
    for h in ("1", "2"):
        with np.load(ROOT / "evidence" / f"trades_{h}.npz", allow_pickle=False) as trades:
            last_exit[h] = int(trades["exit"].max())
    rows = list(benchmark_rows(bartlett, sabr, result_dir, last_exit))
    check_table(rows, reference)
    with (out / "benchmarks.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(FIELDS)
        writer.writerows(rows)
    for row in rows:
        print(f"{row[0]}, {row[1]} session(s): {row[4]:,} hedges, gain {row[8]:+.4f}%")
    print(f"All eight comparisons verified. {out / 'benchmarks.csv'}")
    return 0
