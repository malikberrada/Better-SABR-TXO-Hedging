"""Single planned evaluation on the previously sealed 2026-12-07 to 2027-12-03 window."""

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone
import io
import json
from pathlib import Path
from urllib.request import Request, urlopen

from threadpoolctl import threadpool_limits

from .backend import select
from .confirm_data import month_panel, months
from .confirm_eval import save_json
from .dataio import DATA, atomic, digest, read_download
from .durable_run import download, market_panels, specs
from .floor_data import session_rows, scenario_inputs
from .floor_eval import compare, METHODS, BLOCKS
from .floor_pool import pooled, pooled_result
from .floor_run import frozen, write_market_sample
from .history import history_url
from .progress import Progress

START, END = "20261207", "20271203"


def status(today=None):
    # A full day after the last scheduled close avoids preclose or partial-day evaluation.
    today = today or (datetime.now(timezone.utc) + timedelta(hours=8)).date()
    return dict(
        start=START,
        last_close=END,
        as_of_exchange_date=today.isoformat(),
        status="awaiting_final_close"
        if today <= date(2027, 12, 3)
        else "ready_to_check_archives",
        freeze_sha256=digest((DATA / "floor_freeze.json").read_bytes()),
    )


def validate_source(raw, kind, month):
    rows = csv.DictReader(io.StringIO(raw.decode("cp950")))
    seen = set()
    for row in rows:
        if (
            row["契約"].strip() != ("TXO" if kind == "opt" else "TX")
            or row["交易時段"].strip() != "一般"
        ):
            continue
        dt = row["交易日期"].replace("/", "")
        if dt[:6] != month:
            raise ValueError("Unexpected record outside requested month")
        seen.add(dt)
    if not seen or (month == END[:6] and max(seen) < END):
        raise ValueError("Exchange file does not yet cover the fixed evaluation window")
    return len(seen)


def download_future(cache, jobs, progress):
    prices = cache / "forward-20261207-20271203"
    prices.mkdir(parents=True, exist_ok=True)
    manifest = prices / "sources.json"
    saved = json.loads(manifest.read_text()) if manifest.is_file() else {}
    items = [(m, k) for m in months(START[:6], END[:6]) for k in ("opt", "fut")]

    def fetch(item):
        m, k = item
        name = f"{k}_{m}.csv"
        p = prices / name
        url = history_url(m, k)
        if name in saved:
            if digest(p.read_bytes()) != saved[name]["sha256"]:
                raise ValueError("Published future capture changed: " + name)
            return name, saved[name]
        req = Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urlopen(req, timeout=90) as response:
            raw = read_download(response, lambda *_: None)
        n = validate_source(raw, k, m)
        atomic(p, raw)
        return name, dict(url=url, bytes=len(raw), sha256=digest(raw), sessions=n)

    with progress.stage(
        "TAIFEX | capture des mois de la réserve prospective", len(items)
    ) as up:
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            futures = [pool.submit(fetch, x) for x in items]
            for i, done in enumerate(as_completed(futures), 1):
                key, val = done.result()
                saved[key] = val
                up(i, key)
    save_json(manifest, saved)
    return prices


def evaluate_window(
    start, end, panel, cache, out, device, progress, *, filename="forward.json"
):
    fit = frozen()
    daily = {}
    selected = [r for r in panel if start <= r[0].date < end]
    if not selected:
        raise ValueError("Empty opening period")
    report = {}
    for name in ("overnight", "gap"):
        rows, coverage = session_rows(selected, cache, progress, end=end, kind=name)
        scenario_inputs(rows, panel, device, progress)
        daily[name] = write_market_sample(name, rows, fit, out, progress, coverage)
        report[name] = {ref: compare(daily[name], ref, BLOCKS) for ref in METHODS[1:]}
    if all(len(v["n"]) for v in daily.values()):
        report["pooled"] = pooled_result(pooled([daily["overnight"], daily["gap"]]))
    for method in METHODS[1:]:
        bounds = [
            report[n][method].get("ic95", {}).get("5") for n in ("overnight", "gap")
        ]
        report[method + "_both_lower_above_4"] = all(
            ci is not None and ci[0] > 4.0 for ci in bounds
        )
    save_json(out / filename, report)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    action = p.add_mutually_exclusive_group()
    action.add_argument("--status", action="store_true")
    action.add_argument(
        "--replay-history",
        action="store_true",
        help="Supplementary historical replay of the prospective procedure on 2019-2026 exchange books",
    )
    p.add_argument("--cache", type=Path, default=Path("sabr-cache"))
    p.add_argument("--out", type=Path)
    p.add_argument("--backend", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument(
        "--progress", choices=("auto", "always", "plain", "off"), default="auto"
    )
    a = p.parse_args()
    if not 1 <= a.jobs <= 32:
        p.error("jobs must be between 1 and 32")
    frozen()
    a.out = a.out or Path("sabr-floor-replay" if a.replay_history else "sabr-forward")
    if a.replay_history:
        pr = Progress(a.progress)
        with threadpool_limits(1):
            _, test = specs("modern")
            download(a.cache, test, True, a.jobs, pr)
            base = [
                r for period in test for r in market_panels(a.cache, period, a.jobs, pr)
            ]
            panel = (
                [r for r in base if r[0].date < "20261101"]
                + month_panel(a.cache, "202611", "202612")
                + month_panel(a.cache, "202612", "202612")
            )
            device = select(a.backend)
            try:
                hist = evaluate_window(
                    "20190101",
                    "20261204",
                    panel,
                    a.cache,
                    a.out,
                    device,
                    pr,
                    filename="historical_replay.json",
                )
            finally:
                device.close()
        print(json.dumps(hist["pooled"], indent=2))
        return
    state = status()
    print(json.dumps(state, indent=2), flush=True)
    if a.status or state["status"] != "ready_to_check_archives":
        return
    pbar = Progress(a.progress)
    with threadpool_limits(1):
        cache = download_future(a.cache, a.jobs, pbar)
        panel = market_panels(cache, (START[:6], END[:6], 0.06), a.jobs, pbar)
        device = select(a.backend)
        try:
            r = evaluate_window(START, END, panel, cache, a.out, device, pbar)
        finally:
            device.close()
    print(json.dumps({k: v for k, v in r.items() if "above_4" in k}, indent=2))


if __name__ == "__main__":
    main()
