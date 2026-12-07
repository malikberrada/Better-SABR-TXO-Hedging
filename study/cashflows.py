"""After-fee cash flows per target option, option hedge and normalized TX hedge."""
import hashlib

import numpy as np

from sabrcurve.quoted import option_fee
from sabrcurve.quoted_futures import tx_cashflow

PRICE_FIELDS = ("target_ask", "target_exit_bid", "hedge_bid", "hedge_exit_ask",
                "tx_bid0", "tx_ask0", "tx_bid1", "tx_ask1", "forward")


def unit_cashflows(quotes):
    """Use observed execution sides, the study fees and index-point units."""
    buy, sell = quotes["target_ask"], quotes["target_exit_bid"]
    short, cover = quotes["hedge_bid"], quotes["hedge_exit_ask"]
    tx = [quotes[key] for key in ("tx_bid0", "tx_ask0", "tx_bid1", "tx_ask1")]
    return {
        "target_cash": sell - buy - option_fee(buy, sell),
        "option_cash": short - cover - option_fee(short, cover),
        "short_tx_cash": tx_cashflow(1.0, *tx),
        "long_tx_cash": tx_cashflow(-1.0, *tx),
    }


def portfolio_error(trades, h, q):
    """After-fee error in basis points of the entry forward. Positive h sells TX."""
    future = np.where(h == 0, 0., np.abs(h) *
                      np.where(h >= 0, trades["short_tx_cash"], trades["long_tx_cash"]))
    return (trades["target_cash"] + q * trades["option_cash"] + future) * 10_000 / trades["forward"]


def quote_fingerprint(quotes, rows):
    """SHA-256 of the nine ordered float64 columns with canonical missing values."""
    digest = hashlib.sha256()
    for name in PRICE_FIELDS:
        column = np.array(quotes[name][rows], dtype="<f8", order="C", copy=True)
        column[np.isnan(column)] = np.nan
        digest.update(column.tobytes())
    return digest.hexdigest()
