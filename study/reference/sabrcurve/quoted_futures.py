"""Directional front-TX execution on TAIFEX regular-session bid and ask quotes."""

import csv
from pathlib import Path
import numpy as np

from .confirm_data import finite
from .quoted import option_fee, usable_side


def closing_quotes(root, months, progress):
    quotes = {}
    with progress.stage("TX | cotations de la séance régulière", len(months)) as up:
        for step, m in enumerate(sorted(months), 1):
            with (Path(root) / f"fut_{m}.csv").open(encoding="cp950", newline="") as f:
                for r in csv.DictReader(f):
                    symbol = r["到期月份(週別)"].strip()
                    if (
                        r["契約"].strip() != "TX"
                        or r["交易時段"].strip() != "一般"
                        or len(symbol) != 6
                    ):
                        continue
                    key = (r["交易日期"].replace("/", ""), symbol)
                    pair = (finite(r["最後最佳買價"]), finite(r["最後最佳賣價"]))
                    if key in quotes:
                        raise ValueError("Ambiguous regular TX quote " + repr(key))
                    quotes[key] = pair
            up(step, m)
    return quotes


def tx_cashflow(h, bid0, ask0, bid1, ask1):
    """Hedging P&L in index points for a signed futures ratio."""
    entry = np.where(h >= 0, bid0, ask0)
    exit_ = np.where(h >= 0, ask1, bid1)
    fee_points = 2 * (12.0 + 8.0 + 10.0) / 200.0 + 0.00002 * (entry + exit_)
    return np.where(h == 0, 0.0, -h * (exit_ - entry) - abs(h) * fee_points)


def add_futures(rows, panel, root, progress):
    dates = rows["date"]
    closing = rows["close_date"]
    contracts = {
        day.date: info[0] if info is not None else "" for day, _, _, info in panel
    }
    symbols = np.asarray([contracts[d] for d in dates])
    months = {d[:6] for d in set(dates) | set(closing)}
    quotes = closing_quotes(root, months, progress)
    missing = (np.nan, np.nan)
    b0, a0 = np.asarray([quotes.get(k, missing) for k in zip(dates, symbols)]).T
    b1, a1 = np.asarray([quotes.get(k, missing) for k in zip(closing, symbols)]).T
    rows.update(
        tx_contract=symbols,
        tx_bid_open=b0,
        tx_ask_open=a0,
        tx_bid_close=b1,
        tx_ask_close=a1,
    )
    settle_futures(rows)


def settle_futures(rows):
    b0, a0, b1, a1 = (
        rows[k] for k in ("tx_bid_open", "tx_ask_open", "tx_bid_close", "tx_ask_close")
    )
    short_ok = usable_side(b0, a0, "bid") & usable_side(a1, b1, "ask")
    long_ok = usable_side(a0, b0, "ask") & usable_side(b1, a1, "bid")
    holdings = np.asarray(
        [rows[p + "h_" + s] for p in ("", "fine_") for s in ("model", "bartlett")]
    )
    need_short = np.any(holdings > 0, axis=0)
    need_long = np.any(holdings < 0, axis=0)
    fully = (
        rows["quoted_both_options"] & (~need_short | short_ok) & (~need_long | long_ok)
    )
    rows["quoted_portfolio"] = fully
    rows["two_sided_tx_portfolio"] = rows["quoted_both_options"] & short_ok & long_ok
    buy, sell = rows["target_ask_open"], rows["target_bid_close"]
    target = sell - buy - option_fee(buy, sell)
    s, repurchase = rows["hedge_bid_open"], rows["hedge_ask_close"]
    option = s - repurchase - option_fee(s, repurchase)
    for prefix in ("", "fine_"):
        for tag in ("model", "bartlett"):
            h = rows[prefix + "h_" + tag]
            q = rows[prefix + "q_" + tag]
            cash = target + q * option + tx_cashflow(h, b0, a0, b1, a1)
            rows[prefix + "e_full_" + tag] = np.where(
                fully, cash * 1e4 / rows["forward"], np.nan
            )
