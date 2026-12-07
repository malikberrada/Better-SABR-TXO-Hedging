"""TXO hedge sale at the observed opening bid and repurchase at the next observed ask."""

from datetime import timedelta
import numpy as np

from .durable_pair import row_key, MISSING
from .durable_pair_fit import policy
from .hedge import FEES
from .market import iso

FEATURES = ("ca", "ch", "av", "fb", "tree", "cost")
CONVENTIONS = {
    "hedge_quotes": ("quoted_hedge", "mark"),
    "both_quoted_target_marked": ("quoted_both_options", "mark"),
    "both_option_quotes": ("quoted_both_options", "trade"),
    "matched_portfolio_marks": ("quoted_portfolio", "mark"),
    "matched_portfolio_options": ("quoted_portfolio", "trade"),
    "full_quotes": ("quoted_portfolio", "full"),
    "four_sided_tx": ("two_sided_tx_portfolio", "full"),
}


def usable_side(price, opposite, side):
    """Check the traded side. A missing opposite quote cannot cross it."""
    price, opposite = np.broadcast_arrays(price, opposite)
    ordered = price <= opposite if side == "bid" else price >= opposite
    return np.isfinite(price) & (price > 0) & (~np.isfinite(opposite) | ordered)


def option_fee(buy, sell):
    # 20 TWD per side / 50 TWD per index point, plus tax on both premiums.
    return 0.8 + 0.001 * (buy + sell)


def strict_series(day, series):
    return (
        np.count_nonzero(
            (day.series == series) & ~day.held & (abs(np.log(day.k / day.f)) <= 0.06)
        )
        >= 8
    )


class QuoteLedger:
    """Opening predictors are kept separate from closing quotes used for scoring."""

    def __init__(self, cutoff):
        self.cutoff = cutoff
        self.parts = []

    def record(
        self, day, ids, j, ca, ch, av, fb, features, cost, entry, exit_, valid, *, books
    ):
        keep = valid[ids] & (day.held[ids] | (day.date <= self.cutoff))
        use = ids[keep]
        n = len(use)
        if n == 0:
            return
        opening, closing = books
        keys = [row_key(day, i) for i in use]
        t0 = np.asarray([opening.get(k, MISSING)[6:8] for k in keys])
        t1 = np.asarray([closing.get(k, MISSING)[6:8] for k in keys])
        self.parts.append(
            dict(
                date=np.full(n, day.date),
                close_date=np.full(
                    n, (iso(day.date) + timedelta(days=1)).strftime("%Y%m%d")
                ),
                series=day.series[use],
                strike=day.k[use],
                side=day.c[use],
                held=day.held[use],
                strict=np.full(n, strict_series(day, day.series[j])),
                days=day.t[use],
                hedge_strike=np.full(n, day.k[j]),
                hedge_side=np.full(n, day.c[j]),
                forward=day.f[use],
                tx_open=np.full(n, day.front),
                tx_move=np.full(n, day.future_move),
                target_mark_change=day.change[use],
                hedge_bid_open=np.full(n, entry[6]),
                hedge_ask_open=np.full(n, entry[7]),
                hedge_bid_close=np.full(n, exit_[6]),
                hedge_ask_close=np.full(n, exit_[7]),
                target_bid_open=t0[:, 0],
                target_ask_open=t0[:, 1],
                target_bid_close=t1[:, 0],
                target_ask_close=t1[:, 1],
                ca=ca[keep],
                ch=ch[keep],
                av=av[keep],
                fb=fb[keep],
                tree=features[keep],
                cost=cost[keep],
            )
        )

    def evaluate(self, est, rule):
        if not self.parts:
            raise ValueError("No selected opening contracts in this sample")
        arrays = {k: np.concatenate([p[k] for p in self.parts]) for k in self.parts[0]}
        self.parts.clear()
        inputs = {k: arrays.pop(k) for k in FEATURES}
        positions = policy(est, rule, inputs)
        return price_trades(arrays, positions)


def price_trades(rows, positions):
    """Compute matched net P&L. Ineligible executions retain a missing error."""
    e = rows
    bid0, ask0, bid1, ask1 = (
        e[k]
        for k in (
            "hedge_bid_open",
            "hedge_ask_open",
            "hedge_bid_close",
            "hedge_ask_close",
        )
    )
    hedge = usable_side(bid0, ask0, "bid") & usable_side(ask1, bid1, "ask")
    target = usable_side(
        e["target_ask_open"], e["target_bid_open"], "ask"
    ) & usable_side(e["target_bid_close"], e["target_ask_close"], "bid")
    e["quoted_hedge"] = hedge
    e["quoted_both_options"] = hedge & target
    e["two_sided_exit"] = hedge & usable_side(bid1, ask1, "bid")
    scale = 1e4 / e["forward"]
    opt = (ask1 - bid0 + option_fee(ask1, bid0)) * scale
    buy = e["target_ask_open"]
    sell = e["target_bid_close"]
    target_trade = (sell - buy - option_fee(buy, sell)) * scale
    for tag, ref in [("model", "model"), ("bartlett", "bartlett_pair")]:
        h, q = positions[ref]
        if not (
            np.isfinite(h + q).all()
            and (q >= -1e-12).all()
            and (q <= 2.0 + 1e-12).all()
        ):
            raise ValueError("Invalid frozen holdings")
        e["h_" + tag], e["q_" + tag] = h, q
        hedge_pnl = (
            h * e["tx_move"] * scale
            + abs(h) * FEES * e["tx_open"] / e["forward"]
            + q * opt
        )
        e["e_mark_" + tag] = np.where(
            hedge, e["target_mark_change"] * scale - hedge_pnl, np.nan
        )
        e["e_trade_" + tag] = np.where(hedge & target, target_trade - hedge_pnl, np.nan)
    return e


def attach_fine(rows, fine):
    for k in (
        "date",
        "series",
        "strike",
        "side",
        "hedge_strike",
        "hedge_side",
        "held",
        "strict",
        "quoted_hedge",
        "quoted_both_options",
        "two_sided_exit",
    ):
        if not np.array_equal(rows[k], fine[k]):
            raise ValueError(
                "Finite-difference refinement changed sample or hedge: " + k
            )
    for field in ("h_model", "q_model", "h_bartlett", "q_bartlett"):
        rows["fine_" + field] = fine[field]
    for convention in ("mark", "trade"):
        for model in ("model", "bartlett"):
            key = "e_" + convention + "_" + model
            rows["fine_" + key] = fine[key]


def group_id(date, held, strict):
    return (
        np.asarray(date, dtype=np.int64) * 4
        + np.asarray(held, dtype=np.int64) * 2
        + np.asarray(strict, dtype=np.int64)
    )


def daily_totals(panel, rows, cutoff):
    eligible = {}
    for day, *_ in panel:
        observed = np.isfinite(day.change + day.future_move)
        for series in np.unique(day.series):
            mask = observed & (day.series == series)
            strict = strict_series(day, series)
            for held in (True, False) if day.date <= cutoff else (True,):
                n = int(np.count_nonzero(mask & (day.held == held)))
                if n:
                    code = int(group_id(day.date, held, strict))
                    eligible[code] = eligible.get(code, 0) + n
    ids = np.array(sorted(eligible))
    codes = group_id(rows["date"], rows["held"], rows["strict"])
    idx = np.searchsorted(ids, codes)
    if not np.array_equal(ids[idx], codes):
        raise ValueError("Unexpected opening group")
    size = len(ids)

    def counts(mask):
        return np.bincount(idx[mask], minlength=size)

    grid = dict(
        date=(ids // 4).astype(str),
        held=ids % 4 >= 2,
        strict=ids % 2 == 1,
        eligible=np.asarray([eligible[key] for key in ids]),
        selected=np.bincount(idx, minlength=size),
        two_sided=counts(rows["two_sided_exit"]),
        hedge_quotes=counts(rows["quoted_hedge"]),
        both_option_quotes=counts(rows["quoted_both_options"]),
        full_quotes=counts(rows["quoted_portfolio"]),
        four_sided_tx=counts(rows["two_sided_tx_portfolio"]),
    )
    if np.any(grid["eligible"] < grid["selected"]):
        raise ValueError("Inconsistent opening counts")
    for name, (mask_field, target) in CONVENTIONS.items():
        mask = rows[mask_field]
        for method in ("model", "bartlett"):
            key = "e_" + target + "_" + method
            for prefix in ("", "fine_"):
                err = rows[prefix + key][mask]
                if not np.isfinite(err).all():
                    raise ValueError("Missing P&L on qualifying quotes")
                grid[name + "_" + prefix + "ss_" + method] = np.bincount(
                    idx[mask], weights=err * err, minlength=size
                )
            err = rows[key][mask]
            grid[name + "_abs_" + method] = np.bincount(
                idx[mask], weights=abs(err), minlength=size
            )
            mx = np.zeros(size)
            np.maximum.at(mx, idx[mask], abs(err))
            grid[name + "_max_" + method] = mx
    return grid
