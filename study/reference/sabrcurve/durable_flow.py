"""Liquidity and intraday sensitivity from the other strikes at the regular close."""

import csv
from pathlib import Path
import numpy as np
from .durable_features import Quote


def num(s):
    try:
        return float(s)
    except (ValueError, TypeError):
        return np.nan


def monthly_flow(root, month):
    days = {}
    with (Path(root) / f"opt_{month}.csv").open(encoding="cp950", newline="") as source:
        for r in csv.DictReader(source):
            if r["契約"].strip() != "TXO" or r["交易時段"].strip() != "一般":
                continue
            series = r["到期月份(週別)"].strip()
            if "/" in series:
                continue
            key = (series, num(r["履約價"]), 1 if r["買賣權"] == "買權" else -1)
            days.setdefault(r["交易日期"].replace("/", ""), {})[key] = tuple(
                num(r[h])
                for h in (
                    "開盤價",
                    "最高價",
                    "最低價",
                    "收盤價",
                    "成交量",
                    "未沖銷契約數",
                    "最後最佳買價",
                    "最後最佳賣價",
                    "結算價",
                )
            )
    return days


class BookFlow:
    def __init__(self, root):
        self.root = Path(root)
        self.month = None
        self.days = {}

    def day(self, date):
        month = date[:6]
        if month != self.month:
            self.days = monthly_flow(self.root, month)
            self.month = month
        return self.days.get(date, {})


def add_flow(d, b, info, q, book):
    n = len(d.k)
    c = d.c
    non = ~d.held
    bars = np.array(
        [
            book.get((str(s), float(k), int(side)), (np.nan,) * 9)
            for s, k, side in zip(d.series, d.k, c)
        ]
    )
    # The reserved object's own price fields are not used, even during training or validation.
    bars[d.held, :4] = np.nan
    vol = np.nan_to_num(bars[:, 4], nan=0.0).clip(0)
    oi = np.nan_to_num(bars[:, 5], nan=0.0).clip(0)
    logvol = np.log1p(vol)
    logoi = np.log1p(oi)
    a = q.anchors
    bart = a[:, 0]
    black = a[:, 1]
    z = q.tree[:, 7]
    dx = dr = 0.0
    if info is not None:
        op, hi, lo, cl = info[1][:4]
        if np.isfinite(op + hi + lo + cl) and min(op, lo) > 0:
            dx = cl - op
            dr = max(hi - lo, 0.0)
    span = np.maximum(
        0.003, d.f * np.array([d.levels[int(v)] for v in d.t]) / np.sqrt(252.0)
    )
    reg = 0.5 * span
    prior_range = c * (bars[:, 1] - bars[:, 2])
    range_diff = (prior_range - bart * dr) * dr / (dr * dr + reg * reg)
    op_diff = ((bars[:, 3] - bars[:, 0]) - bart * dx) * dx / (dx * dx + reg * reg)
    normerr = (bars[:, 3] - b[:, 0]) / span
    values = np.column_stack(
        [
            np.clip(range_diff, -1, 1),
            np.clip(op_diff, -1, 1),
            np.clip(normerr, -0.5, 0.5),
        ]
    )
    valid = non & np.all(np.isfinite(values), axis=1) & (vol > 0)
    smooth = np.zeros((n, 3))
    for t in np.unique(d.t):
        for side in (-1, 1):
            sel = (d.t == t) & (c == side)
            if not sel.any():
                continue
            g = valid & sel
            if g.any():
                w = np.exp(-0.5 * ((z[sel, None] - z[g]) / 0.7) ** 2) * np.minimum(
                    1.0, logvol[g] / 3.0
                )
                smooth[sel] = w @ values[g] / (1 + w.sum(axis=1, keepdims=True))
    lratio = np.empty(n)
    oratio = np.empty(n)
    for t in np.unique(d.t):
        m = d.t == t
        ref = m & non
        lratio[m] = np.clip((logvol[m] - np.median(logvol[ref])) / 3.0, -2.0, 2.0)
        oratio[m] = np.clip((logoi[m] - np.median(logoi[ref])) / 3.0, -2.0, 2.0)
    total = np.sum(vol[non])
    pc = float(np.sum(vol[non] * c[non]) / (total + 1))
    gamma = np.exp(-0.5 * np.minimum(z * z, 60.0))
    side_gamma = c * gamma
    s0 = bounded_flow(bart + smooth[:, 0], c)
    s1 = bounded_flow(bart + smooth[:, 1], c)
    s2 = bounded_flow(
        bart
        + (0.4 * smooth[:, 0] + 0.6 * smooth[:, 1])
        * np.clip(0.6 + 0.2 * lratio, 0.1, 1),
        c,
    )
    extra = np.column_stack(
        [
            smooth,
            smooth[:, :2] * lratio[:, None],
            (bart - black) * lratio,
            gamma * lratio,
            side_gamma * lratio,
            side_gamma * oratio,
            gamma * (vol == 0),
            side_gamma * (vol == 0),
            gamma * pc,
            gamma * pc * np.clip(dx / span, -3, 3),
            gamma * smooth[:, 2] * np.clip(dx / span, -3, 3),
        ]
    )
    return Quote(
        np.column_stack([a, s0, s1, s2]),
        np.column_stack([q.linear, extra]),
        np.column_stack([q.tree, extra, logvol, logoi]),
    )


def bounded_flow(h, side):
    return np.clip(
        h, -(side == -1).astype(float) - 0.12, (side == 1).astype(float) + 0.12
    )
