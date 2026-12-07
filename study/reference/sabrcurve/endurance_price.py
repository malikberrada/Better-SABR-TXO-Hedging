"""Price diagnostics using a surface selected before the historical pricing replay."""

import numpy as np
from .confirm_eval import inference
from .wing import wing_book


def price_records(panel, rule, progress):
    records = []
    with progress.stage(
        "TXO | prix aux strikes réservés et de calibrage", len(panel)
    ) as up:
        for i, (d, sabr, params, _) in enumerate(panel, 1):
            surface = wing_book(
                d, params, rule["width"], rule["weight"], rule["method"]
            )
            price = surface.quote(d.f, d.k, d.t, d.c)
            day = {"date": d.date}
            for key, pick in [("held", d.held), ("fit", ~d.held)]:
                inside = (
                    pick & np.isfinite(d.bid + d.ask) & (d.bid > 0) & (d.ask >= d.bid)
                )
                rec = {
                    "date": d.date,
                    "price_n": int(pick.sum()),
                    "two_sided": int(inside.sum()),
                }
                for tag, pred in [("model", price), ("sabr", sabr[:, 0])]:
                    err = (pred[pick] - d.p[pick]) * 10000 / d.f[pick]
                    rec["price_se_" + tag] = float(err @ err)
                    rec["price_ae_" + tag] = float(abs(err).sum())
                    rec["price_max_" + tag] = float(abs(err).max())
                    rec["inside_" + tag] = int(
                        np.sum(
                            (d.bid[inside] <= pred[inside])
                            & (pred[inside] <= d.ask[inside])
                        )
                    )
                day[key] = rec
            records.append(day)
            up(i, d.date)
    return records


def price_summary(rows, tag):
    rec = [row[tag] for row in rows]
    result = inference(rec, "price", "sabr", "model", [5], 10000, 73091)
    for label in ("model", "sabr"):
        result["mae_" + label + "_bp"] = (
            sum(r["price_ae_" + label] for r in rec) / result["n"]
        )
        result["max_" + label + "_bp"] = max(r["price_max_" + label] for r in rec)
        result["inside_" + label] = sum(r["inside_" + label] for r in rec)
    result["two_sided"] = sum(r["two_sided"] for r in rec)
    return result
