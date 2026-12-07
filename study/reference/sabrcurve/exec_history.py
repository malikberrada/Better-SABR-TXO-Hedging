"""Online estimates of bid and ask sensitivities from earlier nonreserved strikes."""

import numpy as np
from .durable_flow import BookFlow
from .durable_pair import row_key, MISSING
from .market import iso

TERMS = np.array([3.0, 8.0, 18.0, 38.0])
DIST = np.array([0.15, 0.70, 1.45, 2.50])
NAMES = (
    "bid_fast",
    "ask_fast",
    "bid_slow",
    "ask_slow",
    "bid_down",
    "ask_down",
    "bid_up",
    "ask_up",
    "bid_drift",
    "ask_drift",
)


def weights(t, z, c):
    term = np.exp(-0.5 * (np.log(np.maximum(t, 1)[:, None] / TERMS) / 0.75) ** 2)
    dist = np.exp(-0.5 * ((np.abs(z)[:, None] - DIST) / 0.55) ** 2)
    side = np.column_stack((c < 0, c > 0)).astype(float)
    return (
        side[:, :, None, None] * term[:, None, :, None] * dist[:, None, None, :]
    ).reshape(len(t), -1)


class BidAskHistory:
    def __init__(self):
        self.moments = np.zeros((4, 32, 5))
        self.prev = None
        self.last = None

    def observe(self, day, base, info, book):
        if self.last is not None and day.date <= self.last:
            raise ValueError("Supply books in strictly chronological order")
        self.last = day.date
        if self.prev is not None:
            dt, month, f, keys, past, delta, atm, w = self.prev
            gap = (iso(day.date) - iso(dt)).days
            self.moments *= np.exp(
                -np.log(2) * max(1, gap) * np.array([1 / 35, 1 / 180, 1 / 90, 1 / 90])
            )[:, None, None]
            if info and month == info[0] and 1 <= gap <= 5 and len(keys):
                now = np.array([book.get(k, MISSING)[6:8] for k in keys])
                good = (
                    (now[:, 0] > 0)
                    & (now[:, 1] >= now[:, 0])
                    & (past[:, 0] > 0)
                    & (past[:, 1] >= past[:, 0])
                )
                if good.any():
                    vol = np.maximum(0.0025, atm[good] / np.sqrt(252))
                    ret = (day.front / f - 1) / vol
                    residual = np.clip(
                        (now[good] - past[good]) / (f * vol[:, None])
                        - delta[good, None] * ret[:, None],
                        -3.5,
                        3.5,
                    )
                    wg = w[good]
                    norm = np.maximum(1.0, wg.sum(axis=0))
                    v = np.column_stack((ret**2, residual * ret[:, None], residual))
                    updates = (wg.T @ v) / norm[:, None]
                    self.moments[:2] += updates
                    self.moments[2 if day.front < f else 3] += updates
        # Only cross-section neighbours outside the permanent reserve enter the estimator.
        idx = np.flatnonzero(~day.held)
        atm = np.array([day.levels[int(x)] for x in day.t])
        z = np.log(day.f / day.k) / (
            np.maximum(atm, 0.02) * np.sqrt(day.t / 365.0)
        ) + 0.5 * atm * np.sqrt(day.t / 365.0)
        all_w = weights(day.t, z, day.c)
        pred = []
        for j in range(4):
            cov = self.moments[j]
            load = cov[:, 1:3] / (6 + cov[:, 0, None])
            pred.append(
                all_w
                @ np.clip(load, -0.75, 0.75)
                / np.maximum(0.01, all_w.sum(axis=1, keepdims=True))
            )
        drift = self.moments[0, :, 3:5] / (10 + self.moments[0, :, 0, None])
        pred.append(
            all_w
            @ np.clip(drift, -0.6, 0.6)
            / np.maximum(0.01, all_w.sum(axis=1, keepdims=True))
        )
        keys = [row_key(day, i) for i in idx]
        bars = np.array([book.get(k, MISSING)[6:8] for k in keys], float).reshape(-1, 2)
        self.prev = (
            day.date,
            info[0] if info else "",
            day.front,
            keys,
            bars,
            base[idx, 2],
            atm[idx],
            all_w[idx],
        )
        return dict(zip(NAMES, np.column_stack(pred).T))


def enrich_history(datasets, panel, cache, progress):
    hist = BidAskHistory()
    books = BookFlow(cache)
    for data in datasets.values():
        for k in NAMES:
            data[k] = np.zeros(len(data["date"]))
            data["h_" + k] = np.zeros(data["h_strike"].shape)
    with progress.stage(
        "TXO | sensibilités empiriques sur les cotations antérieures", len(panel)
    ) as up:
        for it, (day, base, _, info) in enumerate(panel, 1):
            up(it, day.date)
            value = hist.observe(day, base, info, books.day(day.date))
            ids = {row_key(day, i): i for i in range(len(day.k))}
            for data in datasets.values():
                a = np.searchsorted(data["date"], day.date, side="left")
                b = np.searchsorted(data["date"], day.date, side="right")
                if a == b:
                    continue
                s = slice(a, b)
                si = data["series"][s]
                ii = np.array(
                    [ids[key] for key in zip(si, data["strike"][s], data["side"][s])]
                )
                jj = np.array(
                    [
                        [ids[(ser, k, c)] for k, c in zip(ks, cs)]
                        for ser, ks, cs in zip(
                            si, data["h_strike"][s], data["h_side"][s]
                        )
                    ]
                )
                for k, v in value.items():
                    data[k][s] = v[ii]
                    data["h_" + k][s] = v[jj]
    return datasets
