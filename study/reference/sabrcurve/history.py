"""Optional regeneration of earlier TX calibration statistics from exchange archives."""

import calendar
import csv
from datetime import date, timedelta
from pathlib import Path
from urllib.request import urlopen

from .dataio import atomic, digest, read_download
from .market import prepare

TRAIN_MONTHS = ("202502", "202503", "202504", "202505")
CHECK_MONTHS = ("202506", "202507", "202609")


def history_url(m, kind):
    start = f"{m[:4]}%2F{m[4:]}%2F"
    api, symbol = ("optDataDown", "TXO") if kind == "opt" else ("futDataDown", "TX")
    last = calendar.monthrange(int(m[:4]), int(m[4:]))[1]
    return f"https://www.taifex.com.tw/cht/3/{api}?down_type=1&commodity_id={symbol}&queryStartDate={start}01&queryEndDate={start}{last}"


def calendar_expiry(series):
    y, m = int(series[:4]), int(series[4:6])
    weekday = 4 if "F" in series else 2
    occurrence = int(series[7:]) if len(series) > 6 else 3
    start = date(y, m, 1)
    return start + timedelta(
        days=(weekday - start.weekday()) % 7 + 7 * (occurrence - 1)
    )


def load_history(directory, months, update, hashes=None, *, calibration_band=0.06):
    root = Path(directory)
    opt, fut, dates, series = [], {}, set(), set()
    for i, m in enumerate(months):
        for idx, kind in enumerate(("opt", "fut")):
            name = f"{kind}_{m}.csv"
            path = root / name
            if not path.exists():
                with urlopen(history_url(m, kind), timeout=75) as src:
                    raw = read_download(
                        src,
                        lambda message, stage=i * 2 + idx, name=name: update(
                            stage, f"{name} | {message}"
                        ),
                    )
                if not raw.startswith("交易日期".encode("cp950")):
                    raise ValueError(f"Unexpected exchange response for {name}")
                atomic(path, raw)
            if hashes and digest(path.read_bytes()) != hashes[name]:
                raise ValueError(f"Unexpected snapshot hash for {name}")
            with path.open(encoding="cp950", newline="") as stream:
                for row in csv.DictReader(stream):
                    if row["交易時段"].strip() != "一般":
                        continue
                    if row["契約"].strip() != ("TXO" if kind == "opt" else "TX"):
                        continue
                    d = row["交易日期"].replace("/", "")
                    s = row["到期月份(週別)"].strip()
                    if "/" in s:
                        continue
                    try:
                        p = float(row["結算價"])
                    except ValueError:
                        continue
                    dates.add(d)
                    series.add(s)
                    if kind == "fut":
                        if p > 0 and len(s) == 6 and (d not in fut or s < fut[d][0]):
                            fut[d] = (s, p)
                    else:
                        b, a = row["最後最佳買價"], row["最後最佳賣價"]
                        try:
                            good = 0 < float(b) <= float(a)
                        except ValueError:
                            good = False
                        opt.append(
                            dict(
                                date=d,
                                series=s,
                                strike=row["履約價"],
                                side="C" if row["買賣權"] == "買權" else "P",
                                settle=p,
                                oi=int(row["未沖銷契約數"])
                                if row["未沖銷契約數"].isdigit()
                                else 0,
                                bid=b if good else "",
                                ask=a if good else "",
                            )
                        )
            update(i * 2 + idx + 1, name)
    expiry = {}
    # Contract specifications postpone holiday expiries to the following business day.
    for s in series:
        due = calendar_expiry(s).strftime("%Y%m%d")
        actual = (
            min((x for x in dates if x >= due and x[:6] == due[:6]), default=due)
            if due[:6] in months
            else due
        )
        expiry[s] = actual
    days = prepare(opt, [dict(date=d, front_tx=v[1]) for d, v in fut.items()], expiry, calibration_band=calibration_band)
    import numpy as np

    from .market import iso

    for day in days:
        nxt = (iso(day.date) + timedelta(days=1)).strftime("%Y%m%d")
        if day.date not in fut or nxt not in fut or fut[day.date][0] != fut[nxt][0]:
            day.future_move = np.nan
            day.change[:] = np.nan
        # Official monthly extracts can encode expiration-day option marks as zero.
        day.change[day.t <= 1] = np.nan
    return days
