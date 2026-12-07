"""Recreate the published eligible TXO universe from regular-session opening books."""
from datetime import date
from pathlib import Path
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from sabrcurve.confirm_data import month_panel, months, plus_month
from sabrcurve.durable_flow import BookFlow
from sabrcurve.durable_pair import MISSING
from sabrcurve.exec_data import build
from sabrcurve.progress import Progress
from sabrcurve.market import iso, reserved

# Preserve the month boundaries used in the study's retrospective panels.
SEGMENT_ENDS = {'201312', '201812', '202412', '202507', '202607', '202612'}


def book_context(panel, cache):
    """Opening market breadth and liquidity from nonreserved options in each series."""
    flow = BookFlow(cache)
    context = {}
    for day, _, _, _ in panel:
        book = flow.day(day.date)
        for series in np.unique(day.series):
            for cp in (-1, 1):
                ix = np.flatnonzero((day.series == series) & (day.c == cp) & ~day.held)
                bars = np.asarray([book.get((str(series), day.k[i], cp), MISSING) for i in ix]).reshape(-1, 9)
                if not len(ix):
                    context[(day.date, str(series), cp)] = np.zeros(5)
                    continue
                mid = day.f[ix[0]]
                bid, ask = bars[:, 6:8].T
                paired = (bid > 0) & (ask >= bid) & np.isfinite(ask)
                widths = ((ask - bid) * (10000 / mid))[paired]
                valid_spread = np.percentile(widths, [50, 90]) if len(widths) else [0.,0.]
                context[(day.date, str(series), cp)] = np.array([
                    *valid_spread, np.mean(paired), np.mean(bars[:, 4] >= 1),
                    np.nanmedian(np.log1p(np.maximum(0, np.nan_to_num(bars[:, 4]))))
                ])
    return context


def month_data(cache, out, month):
    cache, out = Path(cache), Path(out)
    output = out / (month + '.npz')
    nxt = plus_month(month)
    last = month if month in SEGMENT_ENDS else nxt
    panel = month_panel(cache, month, last)
    rows = {}
    if panel:
        # A full next month supplies the next two regular closes at a month boundary.
        end = '20261204' if month >= '202611' else (nxt + '28')
        horizons = (1, 2)
        data = build(panel, cache, end, Progress('off'), steps=horizons)
        context = book_context(panel, cache)
        for step, d in data.items():
            if not d:
                continue
            pairs = list(zip(d['date'], d['series'], d['side']))
            d['book_stats'] = np.array([context[q] for q in pairs])
            other = [(dd, ss, -cc) for dd, ss, cc in pairs]
            d['other_book_stats'] = np.array([context[q] for q in other])
            for k, v in d.items():
                rows[f'{step}_{k}'] = v
    temp = out / (month + '.tmp.npz')
    np.savez_compressed(temp, **rows)
    temp.replace(output)
    return month


def prepare(cache, out, jobs=4, start='200601', end='202612'):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    needed = [m for m in months(start,end) if not (out / (m + '.npz')).exists()]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        tasks = [pool.submit(month_data, cache, out, m) for m in needed]
        for i, task in enumerate(as_completed(tasks),1):
            m = task.result()
            if i % 10 == 0 or i == len(tasks):
                print(f'Monthly panels {i}/{len(tasks)} ({m})',flush=True)
