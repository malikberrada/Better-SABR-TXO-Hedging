from collections import defaultdict
from dataclasses import dataclass
from datetime import date, timedelta
import numpy as np
from .benchmark import iv

MAX_DAYS = 45
FREEZE = "20261113"


def iso(s):
    return date(int(s[:4]), int(s[4:6]), int(s[6:8]))


def reserved(k):
    return (int(round(k)) // 50) % 5 == 2


@dataclass
class Day:
    date: str
    series: np.ndarray
    t: np.ndarray
    f: np.ndarray
    k: np.ndarray
    c: np.ndarray
    v: np.ndarray
    p: np.ndarray
    bid: np.ndarray
    ask: np.ndarray
    held: np.ndarray
    change: np.ndarray
    front: float
    future_move: float
    levels: dict


def prepare(options, futures, expiries, *, calibration_band=0.06):
    if not 0.06 <= calibration_band <= 0.25:
        raise ValueError("calibration_band must be between 0.06 and 0.25")
    chain = defaultdict(lambda: defaultdict(dict))
    future = {r["date"]: float(r["front_tx"]) for r in futures}
    month_exp = {k: v for k, v in expiries.items() if len(k) == 6}

    def contract(d):
        return min((s for s, x in month_exp.items() if x >= d), default="")

    for row in options:
        d, ser, k, c = (
            row["date"],
            row["series"],
            float(row["strike"]),
            1 if row["side"] == "C" else -1,
        )
        chain[d][ser][(k, c)] = (
            float(row["settle"]),
            int(row["oi"]),
            float(row["bid"] or "nan"),
            float(row["ask"] or "nan"),
        )
    days = []
    for d, chains in sorted(chain.items()):
        day = iso(d)
        next_d = (day + timedelta(days=1)).strftime("%Y%m%d")
        if d in future and next_d in future and contract(d) == contract(next_d):
            move = future[next_d] - future[d]
        else:
            move = np.nan
        combined = []
        levels = {}
        for ser, rows in chains.items():
            t = (iso(expiries[ser]) - day).days
            if not 1 <= t <= MAX_DAYS:
                continue
            # Parity uses only training strikes, independently of held-out option marks.
            pairs = [
                (abs(p[0] - rows[k, -1][0]), k + p[0] - rows[k, -1][0])
                for (k, c), p in rows.items()
                if c == 1 and (k, -1) in rows and not reserved(k)
            ]
            if len(pairs) < 5:
                continue
            f = float(np.median([v for _, v in sorted(pairs)[:9]]))
            if not np.isfinite(f) or f <= 0:
                continue
            arr = []
            for (k, c), (p, oi, b, a) in sorted(rows.items()):
                if oi < 1 or p < 1 or abs(np.log(k / f)) > (0.06 if reserved(k) else calibration_band) or (c == 1) != (k >= f):
                    continue
                nxt = chain.get(next_d, {}).get(ser, {}).get((k, c))
                # Expiring options have no next-day mark in this sample.
                dp = nxt[0] - p if nxt and np.isfinite(move) else np.nan
                arr.append((ser, t, f, k, c, p, b, a, reserved(k), dp))
            if not arr:
                continue
            m = np.array([r[3] for r in arr])
            side = np.array([r[4] for r in arr])
            prices = np.array([r[5] for r in arr])
            vol = iv(f, m, t / 365, prices, side)
            valid = (vol >= 0.02) & (vol <= 1.75)
            arr = [r + (v,) for r, v, ok in zip(arr, vol, valid) if ok]
            if calibration_band > 0.06:
                central = [r for r in arr if abs(np.log(r[3] / f)) <= 0.06]
                if sum(not r[8] for r in central) >= 8:
                    arr = central
                else:
                    candidates = sorted((r for r in arr if not r[8]), key=lambda r: abs(np.log(r[3] / f)))
                    kept = {r[3] for r in candidates[:16]}
                    arr = [r for r in arr if r[8] or r[3] in kept]
            train = [r for r in arr if not r[8]]
            if len(train) < 8 or len(train) == len(arr):
                continue
            # Interpolate near-ATM IV from training strikes only, using at most seven.
            near = sorted(train, key=lambda r: abs(np.log(r[3] / f)))[:7]
            x = np.array([np.log(r[3] / f) for r in near])
            level = np.polynomial.polynomial.polyfit(
                x, [r[-1] for r in near], min(2, len(near) - 1)
            )[0]
            levels[t] = float(np.clip(level, 0.03, 1.25))
            combined.extend(arr)
        if combined:
            cols = list(zip(*combined))
            series, t, f, k, c, p, b, a, held, dp, vol = [
                np.asarray(col) for col in cols
            ]
            days.append(
                Day(
                    d,
                    series,
                    t,
                    f,
                    k,
                    c,
                    vol,
                    p,
                    b,
                    a,
                    held,
                    dp,
                    future.get(d, np.nan),
                    move,
                    levels,
                )
            )
    return days


def forward_curve(engine, levels, kappa, blend, adjust=None):
    ts = np.array(sorted(levels), dtype=int)
    vol = np.array([levels[t] for t in ts])
    if adjust is not None:
        vol = vol * adjust
    spot, long = vol[0], vol[-1]
    prior = long**2 + (spot**2 - long**2) * np.exp(-kappa * engine.time)
    target = vol**2 * ts / 365
    last = 0
    integrated = 0.0
    curve = prior.copy()
    for days, w in zip(ts, target):
        end = int(days) * engine.substeps
        interval = prior[last:end]
        # Positive forward variances maintain an increasing variance clock.
        ratio = np.clip((w - integrated) / (interval.sum() * engine.dt), 0.12, 5.0)
        curve[last:end] = interval * (1 + blend * (ratio - 1))
        integrated += curve[last:end].sum() * engine.dt
        last = end
    return curve
