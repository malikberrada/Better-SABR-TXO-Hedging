"""Official exchange sessions, SABR marks and features available at the regular close."""

import csv
from pathlib import Path

import numpy as np

from . import benchmark
from .history import load_history


def months(start, end):
    return tuple(
        f"{year}{n:02}"
        for year in range(int(start[:4]), int(end[:4]) + 1)
        for n in range(1, 13)
        if start <= f"{year}{n:02}" <= end
    )


def plus_month(m):
    return (
        str(int(m[:4]) + 1) + "01"
        if m.endswith("12")
        else m[:4] + f"{int(m[4:]) + 1:02}"
    )


def logical_baseline(d, beta=0.5, bump=1.0):
    pred = np.empty((len(d.k), 3))
    pars = {}
    for ser in np.unique(d.series):
        mask = d.series == ser
        tr = mask & ~d.held
        f = d.f[mask][0]
        days = int(d.t[mask][0])
        params = benchmark.fit(
            f, d.k[tr], days / 365, d.c[tr], d.p[tr], beta, d.levels[days]
        )
        pred[mask] = np.column_stack(
            benchmark.predict(f, d.k[mask], days / 365, d.c[mask], beta, params, bump)
        )
        pars[str(ser)] = params
    return pred, pars


def finite(s):
    try:
        return float(s)
    except (ValueError, TypeError):
        return np.nan


def futures_info(root, period):
    """Regular and preceding night session of this trading date, same contract."""
    result = {}
    for m in period:
        with (Path(root) / f"fut_{m}.csv").open(encoding="cp950", newline="") as src:
            for r in csv.DictReader(src):
                contract = r["到期月份(週別)"].strip()
                if r["契約"].strip() != "TX" or len(contract) != 6:
                    continue
                dt = r["交易日期"].replace("/", "")
                group = result.setdefault(dt, {})
                block = group.setdefault(contract, {})
                tag = "regular" if r["交易時段"].strip() == "一般" else "night"
                block[tag] = tuple(
                    finite(r[k])
                    for k in [
                        "開盤價",
                        "最高價",
                        "最低價",
                        "收盤價",
                        "成交量",
                        "結算價",
                    ]
                )
    out = {}
    for dt, contracts in result.items():
        # Keep the nearest contract that traded in the regular session. On expiration
        # the published settle may be zero. Its last regular trade is then observable.
        valid = [
            s for s, b in contracts.items() if b.get("regular", (np.nan,) * 6)[3] > 0
        ]
        if not valid:
            continue
        identifiers = sorted(valid)
        first = contracts[identifiers[0]]
        reg = np.array(first["regular"])
        night = np.array(first.get("night", (np.nan,) * 6))
        other = np.nan
        if len(identifiers) > 1:
            second = contracts[identifiers[1]]["regular"]
            other = second[5] if second[5] > 0 else second[3]
        out[dt] = (identifiers[0], reg, night, float(other))
    return out


def month_panel(root, m, end, hashes=None, step=None, *, calibration_band=0.06):
    period = (m,) if m == end else (m, plus_month(m))
    days = load_history(root, period, step or (lambda *args: None), hashes, calibration_band=calibration_band)
    info = futures_info(root, (m,))
    return [
        (d, *logical_baseline(d), info.get(d.date))
        for d in days
        if d.date.startswith(m)
    ]
