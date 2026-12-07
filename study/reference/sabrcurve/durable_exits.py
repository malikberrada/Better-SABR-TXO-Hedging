"""Secondary original-reserve accounting with a one-sided ask or an exchange settlement."""

import numpy as np
from .hedge import FEES
from .durable_pair_fit import policy, pnl
from .durable_eval import score, write_ledger


class OriginalExits:
    def __init__(self):
        self.rows = {"exit_ask": [], "exit_settlement": []}

    def record(self, day, ids, j, ca, ch, av, fb, features, cost, entry, exit_, valid):
        if not "20261116" <= day.date < "20261204":
            return
        keep = day.held[ids] & valid[ids]
        ids = ids[keep]
        if not len(ids):
            return
        F = day.f[ids]
        bid = entry[6]
        b1, a1 = exit_[6:8]
        for tag, price in (("exit_ask", a1), ("exit_settlement", exit_[8])):
            if not np.isfinite(price) or price <= 0:
                continue
            if tag == "exit_ask" and np.isfinite(b1) and b1 > a1:
                continue
            self.rows[tag].append(
                dict(
                    date=np.full(len(ids), day.date),
                    series=day.series[ids],
                    strike=day.k[ids],
                    side=day.c[ids],
                    hedge_strike=np.full(len(ids), day.k[j]),
                    hedge_side=np.full(len(ids), day.c[j]),
                    y=1e4 * day.change[ids] / F,
                    move=np.full(len(ids), day.future_move) * 1e4 / F,
                    fee=FEES * day.front / F,
                    option_mid=(price - bid) * 1e4 / F,
                    spread=np.zeros(len(ids)),
                    option_fee=(0.8 + 0.001 * (bid + price)) * 1e4 / F,
                    ca=ca[keep],
                    ch=ch[keep],
                    av=av[keep],
                    fb=fb[keep],
                    tree=features[keep],
                    cost=cost[keep],
                )
            )

    def evaluate(self, est, rule, out):
        result = {}
        for tag, rows in self.rows.items():
            if not rows:
                result[tag] = {"n": 0}
                continue
            v = {k: np.concatenate([p[k] for p in rows]) for k in rows[0]}
            h = policy(est, rule, v)
            ledger = {
                k: v[k]
                for k in (
                    "date",
                    "series",
                    "strike",
                    "side",
                    "hedge_strike",
                    "hedge_side",
                    "y",
                    "move",
                    "fee",
                    "option_mid",
                    "spread",
                    "option_fee",
                )
            }
            for name in ("model", "bartlett_pair"):
                tx, option = h[name]
                ledger["h_" + name] = tx
                ledger["q_" + name] = option
                ledger["e_" + name] = pnl(v, tx, option)
            result[tag] = score(
                v["date"], ledger["e_model"], ledger["e_bartlett_pair"], (5, 1)
            )
            write_ledger(out / ("original_" + tag + ".csv.gz"), ledger)
        return result
