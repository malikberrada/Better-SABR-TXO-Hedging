"""Opening-only choice of liquid nonreserved hedge options and subsequent quoted cash flows."""

from collections import defaultdict
from pathlib import Path
import numpy as np
from .confirm_data import futures_info, months
from .durable_flow import BookFlow
from .durable_pair import greeks, row_key, select_hedges, MISSING
from .floor_data import geometry
from .market import iso
from .quoted import usable_side
from .quoted_futures import closing_quotes

CHOICES = ("liquid", "neighbor", "spread")
BAR = ("first", "high", "low", "last", "volume", "oi", "bid", "ask", "settle")
GEO = ("delta", "fine_delta", "classic", "z", "atm", "iv", "nu", "rho")


def opening(day, marks, par, info, book, tx):
    """Construct every choice from the opening snapshot, with no exit argument."""
    geo = dict(zip(GEO, geometry(day, marks, par)))
    vg, gamma = greeks(day, par, False)
    fv = greeks(day, par, True)[0]
    z = geo["z"]
    bars = np.array([book.get(row_key(day, i), MISSING) for i in range(len(z))], float)
    bid, ask = bars[:, 6:8].T
    eligible = (
        (~day.held)
        & (bars[:, 4] >= 1)
        & (bars[:, 5] > 0)
        & (bid > 0)
        & (ask >= bid)
        & np.isfinite(bid + ask)
    )
    old = select_hedges(day, z, book)
    features = {
        **geo,
        "vega": vg,
        "fine_vega": fv,
        "gamma": gamma,
        "mark": marks[:, 0],
        "strike": day.k,
        "side": day.c,
    }
    features.update(zip(BAR, bars.T))
    n = len(day.k)
    bid_slope = np.full(n, np.nan)
    ask_slope = np.full(n, np.nan)
    bwidth = np.full(n, np.nan)
    awidth = np.full(n, np.nan)
    all_i = []
    all_j = []
    for ser, legacy in old.items():
        group = day.series == ser
        ids = np.flatnonzero(group & (np.arange(n) != legacy))
        if not len(ids):
            continue
        choices = np.flatnonzero(group & eligible & (abs(z) <= 3))
        if not len(choices):
            continue
        # Estimate local bid/ask slopes only from other strikes. A target never supplies its own neighbor.
        for s in (-1, 1):
            same = np.flatnonzero(group & (day.c == s))
            pool = np.flatnonzero(group & eligible & (day.c == s))
            if len(pool) < 2:
                continue
            for i in same:
                use = pool[pool != i]
                if len(use) < 2:
                    continue
                use = use[np.argsort(abs(day.k[use] - day.k[i]), kind="stable")[:5]]
                offset = day.k[use] - day.k[i]
                weights = 1 / (0.25 + np.abs(offset) / max(1.0, 0.003 * day.f[i]))
                x = offset - np.average(offset, weights=weights)
                den = weights @ (x * x)
                if den <= 0:
                    continue
                # Homogeneity slope of a sticky-moneyness executable premium.
                for values, ds, width in (
                    (bid, bid_slope, bwidth),
                    (ask, ask_slope, awidth),
                ):
                    derivative = (weights * x) @ values[use] / den
                    fitted = np.average(
                        values[use] - derivative * offset, weights=weights
                    )
                    ds[i] = np.clip(
                        (fitted - day.k[i] * derivative) / day.f[i], -1.4, 1.4
                    )
                    width[i] = fitted
        width = (ask[choices] - bid[choices]) * 10000 / day.f[choices]
        rel = 2 * (ask[choices] - bid[choices]) / (ask[choices] + bid[choices])
        diff = np.abs(z[ids, None] - z[choices][None, :])
        opposite = day.c[ids, None] != day.c[choices][None, :]
        equal = ids[:, None] == choices[None, :]
        near = (
            diff + 0.35 * opposite + 0.65 * np.minimum(rel, 2) + 0.025 * np.log1p(width)
        )
        cheap = (
            0.40 * diff
            + 0.20 * opposite
            + 1.4 * np.minimum(rel, 2)
            + 0.15 * np.log1p(width)
        )
        for score in (near, cheap):
            score[equal] = np.inf
        j = np.column_stack(
            (
                np.full(len(ids), legacy),
                choices[near.argmin(axis=1)],
                choices[cheap.argmin(axis=1)],
            )
        )
        if (j == ids[:, None]).any():
            raise ValueError("A target cannot hedge itself")
        all_i.extend(ids)
        all_j.extend(j)
    if not all_i:
        return None
    ii = np.array(all_i)
    jj = np.array(all_j)
    features.update(
        bid_delta=bid_slope,
        ask_delta=ask_slope,
        neighbor_bid=bwidth,
        neighbor_ask=awidth,
    )
    state = {k: np.asarray(v)[ii] for k, v in features.items()}
    state.update({"h_" + k: np.asarray(v)[jj] for k, v in features.items()})
    columns = dict(
        series=day.series[ii],
        forward=day.f[ii],
        days=day.t[ii],
        held=day.held[ii],
        tx0=np.full(len(ii), day.front),
        date=np.full(len(ii), day.date),
        tx_bid0=np.full(len(ii), tx[0]),
        tx_ask0=np.full(len(ii), tx[1]),
    )
    for name, val in zip(("open", "high", "low", "last", "volume", "settle"), info[1]):
        columns["tx_" + name] = np.full(len(ii), val)
    columns["next_tx"] = np.full(len(ii), info[3])
    return {**state, **columns}, ii, jj


def build(panel, cache, end, progress, *, steps=(1, 2)):
    first = panel[0][0].date
    mm = months(first[:6], end[:6])
    txbook = closing_quotes(cache, mm, progress)
    calendar = futures_info(cache, mm)
    sessions = sorted(d for d in calendar if d <= end)
    loc = {d: i for i, d in enumerate(sessions)}
    books = [BookFlow(cache) for _ in range(max(steps) + 1)]
    chunks = {s: defaultdict(list) for s in steps}
    with progress.stage(
        "TXO | carnets, choix des couvertures et prix de rachat", len(panel)
    ) as up:
        for seq, (day, marks, par, info) in enumerate(panel, 1):
            up(seq, day.date)
            if day.date not in loc or info is None:
                continue
            t = loc[day.date]
            month = info[0]
            op = opening(
                day,
                marks,
                par,
                info,
                books[0].day(day.date),
                txbook.get((day.date, month), (np.nan, np.nan)),
            )
            if op is None:
                continue
            state, ii, jj = op
            for horizon in steps:
                if t + horizon >= len(sessions):
                    continue
                close = sessions[t + horizon]
                if calendar[close][0] != month:
                    continue
                gap = (iso(close) - iso(day.date)).days
                keep = (day.t[ii] > gap) & usable_side(
                    state["ask"], state["bid"], "ask"
                )
                if not keep.any():
                    continue
                exitbook = books[horizon].day(close)
                exitbars = np.asarray(
                    [
                        exitbook.get(row_key(day, i), MISSING)[6:8]
                        for i in range(len(day.k))
                    ]
                )
                b, a = exitbars.T
                tb = np.where(usable_side(b[ii], a[ii], "bid"), b[ii], np.nan)
                ha = np.where(usable_side(a[jj], b[jj], "ask"), a[jj], np.nan)
                t1, u1 = txbook.get((close, month), (np.nan, np.nan))
                for k, v in state.items():
                    chunks[horizon][k].append(v[keep])
                extra = dict(
                    close_date=np.full(len(ii), close),
                    gap=np.full(len(ii), gap),
                    bid1=tb,
                    h_ask1=ha,
                    tx_bid1=np.full(len(ii), t1),
                    tx_ask1=np.full(len(ii), u1),
                )
                for k, v in extra.items():
                    chunks[horizon][k].append(v[keep])
    return {
        s: {k: np.concatenate(v) for k, v in cols.items()} for s, cols in chunks.items()
    }


def load_npz(path):
    with np.load(Path(path), allow_pickle=False) as z:
        return dict(z)
