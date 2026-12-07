"""Matched entry state and actual TX/TXO round trips for the floor study."""

import csv
import gzip
from pathlib import Path

import numpy as np

from .benchmark import hagan
from .confirm_data import months
from .confirm_eval import bump_predictions
from .durable_flow import BookFlow
from .durable_pair import greeks, MISSING, row_key, select_hedges
from .market import iso
from .quoted import usable_side
from .quoted_futures import closing_quotes

KEYS = (
    "date",
    "close_date",
    "series",
    "strike",
    "side",
    "held",
    "days",
    "hedge_strike",
    "hedge_side",
)
PRICES = (
    "forward",
    "tx_open",
    "hedge_bid_open",
    "hedge_ask_open",
    "hedge_ask_close",
    "target_bid_open",
    "target_ask_open",
    "target_bid_close",
    "tx_bid_open",
    "tx_ask_open",
    "tx_bid_close",
    "tx_ask_close",
)
BASE = tuple(
    prefix + leg + "_bartlett" for prefix in ("", "fine_") for leg in ("h", "q")
)
GEOMETRY = (
    "ds",
    "dh",
    "fine_ds",
    "fine_dh",
    "black_ds",
    "black_dh",
    "zt",
    "zh",
    "atm",
    "vh",
    "nu",
    "rho",
)
STRINGS = ("date", "close_date", "series")


def arrays(table):
    return {
        k: np.asarray(v, dtype=str if k in STRINGS else bool if k == "held" else float)
        for k, v in table.items()
    }


def read_primary(path, start, end, progress):
    data = {k: [] for k in (*KEYS, *PRICES, *BASE)}
    with Path(path).open("rb") as handle, gzip.open(handle, "rt", newline="") as stream:
        with progress.stage(
            "TXO | intervalles entièrement cotés", Path(path).stat().st_size
        ) as up:
            for i, r in enumerate(csv.DictReader(stream)):
                if i % 1024 == 0:
                    up(handle.tell(), r["date"])
                if r["quoted_portfolio"] != "True" or not start <= r["date"] < end:
                    continue
                for k in data:
                    data[k].append(r[k] == "True" if k == "held" else r[k])
    if not data["date"]:
        raise ValueError("Empty fully quoted primary cohort")
    return arrays(data)


def geometry(d, standard, par):
    fine = (4 * bump_predictions(d, par, 0.25) - bump_predictions(d, par, 0.5)) / 3
    t = d.t / 365.0
    vol = np.empty(len(t))
    nu = np.empty_like(vol)
    rho = np.empty_like(vol)
    for ser, (a, r, n) in par.items():
        m = d.series == ser
        vol[m] = np.clip(hagan(d.f[m], d.k[m], t[m], a, 0.5, r, n), 0.035, 1.65)
        nu[m], rho[m] = n, r
    z = np.log(d.f / d.k) / (vol * np.sqrt(t)) + 0.5 * vol * np.sqrt(t)
    atm = np.asarray([d.levels[int(v)] for v in d.t])
    return standard[:, 2], fine[:, 2], standard[:, 1], z, atm, vol, nu, rho


def fill_geo(day_inputs, target, hedge):
    ds, fine, black, z, atm, vol, nu, rho = day_inputs
    return dict(
        ds=ds[target],
        dh=ds[hedge],
        fine_ds=fine[target],
        fine_dh=fine[hedge],
        black_ds=black[target],
        black_dh=black[hedge],
        zt=z[target],
        zh=z[hedge],
        atm=atm[target],
        vh=vol[hedge],
        nu=nu[hedge],
        rho=rho[hedge],
    )


def enrich(data, panel, progress):
    dates = data["date"]
    for k in GEOMETRY:
        data[k] = np.full(len(dates), np.nan)
    if np.any(dates[1:] < dates[:-1]):
        raise ValueError("Primary ledger must be chronological")
    with progress.stage("TXO | sensibilités à la clôture d’entrée", len(panel)) as up:
        for k, (d, baseline, params, _) in enumerate(panel, 1):
            left, right = (
                np.searchsorted(dates, d.date),
                np.searchsorted(dates, d.date, side="right"),
            )
            if right > left:
                loc = slice(left, right)
                keys = {row_key(d, j): j for j in range(len(d.k))}
                i = np.asarray(
                    [
                        keys[key]
                        for key in zip(
                            data["series"][loc], data["strike"][loc], data["side"][loc]
                        )
                    ]
                )
                j = np.asarray(
                    [
                        keys[key]
                        for key in zip(
                            data["series"][loc],
                            data["hedge_strike"][loc],
                            data["hedge_side"][loc],
                        )
                    ]
                )
                np.testing.assert_allclose(
                    data["forward"][loc], d.f[i], rtol=0, atol=1e-7
                )
                for tag, value in fill_geo(geometry(d, baseline, params), i, j).items():
                    data[tag][loc] = value
                for prefix in ("", "fine_"):
                    expected = np.clip(
                        data[prefix + "ds"][loc]
                        - data[prefix + "q_bartlett"][loc] * data[prefix + "dh"][loc],
                        -3,
                        3,
                    )
                    np.testing.assert_allclose(
                        expected, data[prefix + "h_bartlett"][loc], rtol=1e-7, atol=1e-7
                    )
            up(k, d.date)
    if any(not np.isfinite(data[k]).all() for k in GEOMETRY):
        raise ValueError("Opening geometry missing")
    return data


def session_rows(panel, root, progress, end="20261204", kind="gap", exclude_dates=()):
    """Select all next-session round trips with the requested calendar gap."""
    if kind not in ("gap", "overnight"):
        raise ValueError("Unknown closing horizon")
    exclude_dates = set(exclude_dates)
    first = min(d.date for d, *_ in panel)
    quotes = closing_quotes(root, months(first[:6], end[:6]), progress)
    from .confirm_data import futures_info

    cal = futures_info(root, months(first[:6], end[:6]))
    sessions = sorted(x for x in cal if x <= end)
    next_date = dict(zip(sessions, sessions[1:]))
    books = BookFlow(root)
    cols = {key: [] for key in (*KEYS, *PRICES, *BASE, *GEOMETRY)}
    audit = dict(
        opening_days=0,
        held_before_quotes=0,
        selected_hedge=0,
        both_options=0,
        qualified=0,
    )
    with progress.stage(
        "TXO | prix exécutables de la séance suivante (" + kind + ")", len(panel)
    ) as up:
        for it, (d, baseline, par, info) in enumerate(panel, 1):
            up(it, d.date)
            nxt = next_date.get(d.date)
            if not nxt or info is None:
                continue
            gap = (iso(nxt) - iso(d.date)).days
            if (
                (gap >= 2) != (kind == "gap")
                or d.date in exclude_dates
                or cal[nxt][0] != info[0]
            ):
                continue
            audit["opening_days"] += 1
            audit["held_before_quotes"] += int(np.sum(d.held & (d.t > gap)))
            opening, closing = books.day(d.date), books.day(nxt)
            if not opening or not closing:
                continue
            geo = geometry(d, baseline, par)
            choices = select_hedges(d, geo[3], opening)
            if not choices:
                continue
            vega = greeks(d, par, False)[0]
            vf = greeks(d, par, True)[0]
            b0, a0 = quotes.get((d.date, info[0]), (np.nan, np.nan))
            b1, a1 = quotes.get((nxt, info[0]), (np.nan, np.nan))
            for ser, j in choices.items():
                ids = np.flatnonzero(d.held & (d.series == ser) & (d.t > gap))
                audit["selected_hedge"] += len(ids)
                if not len(ids):
                    continue
                hb, ha = opening[row_key(d, j)][6:8]
                hb1, har = closing.get(row_key(d, j), MISSING)[6:8]
                if not usable_side(hb, ha, "bid") or not usable_side(har, hb1, "ask"):
                    continue
                cost = (ha - hb + 0.8 + 0.001 * (ha + hb)) / max(1.0, 0.5 * (ha + hb))
                for i in ids:
                    tb, ta = opening.get(row_key(d, i), MISSING)[6:8]
                    te, tx = closing.get(row_key(d, i), MISSING)[6:8]
                    if not (usable_side(ta, tb, "ask") and usable_side(te, tx, "bid")):
                        continue
                    audit["both_options"] += 1
                    row = dict(
                        date=d.date,
                        close_date=nxt,
                        series=ser,
                        strike=d.k[i],
                        side=d.c[i],
                        held=True,
                        days=d.t[i],
                        hedge_strike=d.k[j],
                        hedge_side=d.c[j],
                        forward=d.f[i],
                        tx_open=d.front,
                        hedge_bid_open=hb,
                        hedge_ask_open=ha,
                        hedge_ask_close=har,
                        target_bid_open=tb,
                        target_ask_open=ta,
                        target_bid_close=te,
                        tx_bid_open=b0,
                        tx_ask_open=a0,
                        tx_bid_close=b1,
                        tx_ask_close=a1,
                    )
                    row.update(fill_geo(geo, i, j))
                    for p, ve in (("", vega), ("fine_", vf)):
                        q = float(np.clip(ve[i] / max(1e-8, ve[j]), 0, 2)) / (
                            1 + 2 * cost
                        )
                        h = float(np.clip(row[p + "ds"] - q * row[p + "dh"], -3, 3))
                        row.update({p + "q_bartlett": q, p + "h_bartlett": h})
                    hs = [row[p + "h_bartlett"] for p in ("", "fine_")]
                    if max(hs) > 0 and not (
                        usable_side(b0, a0, "bid") and usable_side(a1, b1, "ask")
                    ):
                        continue
                    if min(hs) < 0 and not (
                        usable_side(a0, b0, "ask") and usable_side(b1, a1, "bid")
                    ):
                        continue
                    audit["qualified"] += 1
                    for key in cols:
                        cols[key].append(row[key])
    return arrays(cols), audit


SCENARIOS = (
    "sim_ds",
    "sim_dh",
    "sim_var",
    "sim_cross",
    "sim_mt",
    "sim_mh",
    "mark_t",
    "mark_h",
)


def scenario_inputs(data, panel, backend, progress):
    """Use only completed past surface changes to estimate joint conditional risk."""
    from .durable_features import SurfaceHistory, opening

    hist = SurfaceHistory()
    hist.collect_pairs = True
    dates = data["date"]
    for key in SCENARIOS:
        data[key] = np.full(len(dates), np.nan)
    if np.any(dates[1:] < dates[:-1]):
        raise ValueError("Input intervals must be ordered")
    with progress.stage(
        "TXO | scénarios historiques de forward et de smile", len(panel)
    ) as up:
        for seq, (d, base, par, info) in enumerate(panel, 1):
            up(seq, d.date)
            lo, hi = (
                np.searchsorted(dates, d.date),
                np.searchsorted(dates, d.date, side="right"),
            )
            if lo == hi:
                hist.observe(d, base, par, info)
                continue
            opening(d, base, par, info, hist, backend)
            keys = {row_key(d, k): k for k in range(len(d.k))}
            for i in range(lo, hi):
                target = keys[data["series"][i], data["strike"][i], data["side"][i]]
                hedge = keys[
                    data["series"][i], data["hedge_strike"][i], data["hedge_side"][i]
                ]
                data["mark_t"][i] = base[target, 0]
                data["mark_h"][i] = base[hedge, 0]
                item = hist.last_scenarios.get(int(d.t[target]))
                if item is None:
                    continue
                ids, marks, steps, w = item
                j = np.searchsorted(ids, [target, hedge])
                denom = w @ (steps * steps)
                if denom < 1e-12:
                    continue
                m = marks[j]
                slopes = m @ (w * steps) / denom
                rem = (m - slopes[:, None] * steps) * data["forward"][i]
                mt, mh = rem @ w
                data["sim_ds"][i], data["sim_dh"][i] = slopes
                data["sim_var"][i] = w @ (rem[1] ** 2)
                data["sim_cross"][i] = w @ (rem[0] * rem[1])
                data["sim_mt"][i], data["sim_mh"][i] = mt, mh
    if not np.isfinite(data["mark_t"]).all():
        raise ValueError("Missing opening-time SABR mark")
    return data
