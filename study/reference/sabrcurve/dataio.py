"""Pinned sources and deterministic normalization of public observations."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import os
import tempfile
import time
from urllib.request import Request, urlopen

DATA = Path(__file__).resolve().parent / "data"
FIELDS = ["date", "series", "expiry", "strike", "side", "settle", "oi", "bid", "ask"]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def atomic(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        tmp = Path(handle.name)
        try:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def csv_bytes(header, rows):
    out = io.StringIO(newline="")
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    return out.getvalue().encode()


def unpack(data):
    return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))


def number(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def obtain(item, cache, detail):
    path = cache / (item["id"] + ".raw")
    if path.exists():
        data = path.read_bytes()
        if digest(data) == item["sha256"]:
            return data
    # A rolling source changes daily. Ship the original official snapshot as well.
    if "snapshot" in item:
        data = gzip.decompress((DATA / item["snapshot"]).read_bytes())
        if digest(data) != item["sha256"]:
            raise ValueError("Bundled official snapshot hash mismatch")
        atomic(path, data)
        return data
    for attempt in range(3):
        try:
            with urlopen(
                Request(item["url"], headers={"User-Agent": "sabrcurve-research/0.1"}),
                timeout=35,
            ) as stream:
                parts = bytearray()
                while chunk := stream.read(131072):
                    parts.extend(chunk)
                    detail(f"{item['id']} | {len(parts) / 1024:.0f} KiB")
            data = bytes(parts)
            if digest(data) != item["sha256"]:
                raise ValueError(f"SHA-256 mismatch for {item['id']}")
            atomic(path, data)
            return data
        except OSError:
            if attempt == 2:
                raise
            detail(f"{item['id']} | retry {attempt + 2}/3")
            time.sleep(1 + attempt)


def rebuild(dest, cache, progress):
    dest, cache = Path(dest), Path(cache)
    meta = json.loads((DATA / "sources.json").read_text())
    options = {}
    futures = []
    rates = []
    sources = meta["sources"]
    payloads = [None] * len(sources)
    with progress.stage("[1/2] Download and verify SHA-256", len(sources)) as update:
        complete = 0
        lock = Lock()

        def detail(message):
            with lock:
                update(complete, message)

        with ThreadPoolExecutor(max_workers=4) as pool:
            jobs = {
                pool.submit(obtain, item, cache, detail): i
                for i, item in enumerate(sources)
            }
            for job in as_completed(jobs):
                index = jobs[job]
                payloads[index] = job.result()
                with lock:
                    complete += 1
                    update(complete, sources[index]["id"])
    # Source order gives the official two-sided book precedence over mirrored settlements.
    with progress.stage(
        "[2/2] Decode and export market records", len(sources) + 3
    ) as update:
        for index, (item, data) in enumerate(zip(sources, payloads)):
            kind = item["kind"]
            if kind == "option":
                report = json.loads(data)
                if (
                    report.get("data_date") != item["id"]
                    or report["source"]
                    != "https://openapi.taifex.com.tw/v1/DailyMarketReportOpt"
                ):
                    raise ValueError("Unexpected market source/date")
                for row in report["rows"]:
                    if (
                        row["session"] == "一般"
                        and row["cp"] in ("C", "P")
                        and row["price"] is not None
                    ):
                        key = (
                            row["date"],
                            row["expiry"],
                            float(row["strike"]),
                            row["cp"],
                        )
                        options[key] = [
                            float(row["price"]),
                            int(row["oi"] or 0),
                            "",
                            "",
                        ]
            elif kind in ("book", "bookgz"):
                raw = gzip.decompress(data) if kind == "bookgz" else data
                for row in unpack(raw):
                    if (
                        row["契約"].strip() != "TXO"
                        or row["交易時段"].strip() != "一般"
                    ):
                        continue
                    date = row["日期"].replace("/", "")
                    if date != item["id"][4:]:
                        raise ValueError("Unexpected order book date")
                    settle = number(row["結算價"])
                    if settle is None:
                        continue
                    key = (
                        date,
                        row["到期月份(週別)"].strip(),
                        float(row["履約價"]),
                        {"買權": "C", "賣權": "P"}[row["買賣權"].strip()],
                    )
                    b, a = number(row["最後最佳買價"]), number(row["最後最佳賣價"])
                    ok = b is not None and a is not None and 0 < b <= a
                    options[key] = [
                        settle,
                        int(number(row["未沖銷契約量"]) or 0),
                        b if ok else "",
                        a if ok else "",
                    ]
            elif kind == "tx":
                for r in unpack(data):
                    if (
                        r["source"] == "TX"
                        and "2026-10-20" <= r["date"] <= "2026-12-04"
                    ):
                        futures.append((r["date"].replace("-", ""), float(r["close"])))
            elif kind == "rate":
                rates = [
                    (r["TIME_PERIOD"], r["OBS_VALUE"])
                    for r in unpack(data)
                    if r["OBS_VALUE"]
                ]
            update(index + 1, item["id"])
        rows = []
        for (date, series, k, cp), values in sorted(options.items()):
            expiry = meta["expiries"].get(series)
            if expiry and date < expiry and values[0] > 0:
                rows.append((date, series, expiry, k, cp, *values))
        files = {
            "options.csv.gz": gzip.compress(csv_bytes(FIELDS, rows), mtime=0),
            "futures.csv": csv_bytes(["date", "front_tx"], sorted(futures)),
            "estr.csv": csv_bytes(["date", "rate_percent"], sorted(rates)),
        }
        for i, (name, data) in enumerate(files.items(), 1):
            atomic(dest / name, data)
            update(len(sources) + i, name)
        atomic(
            dest / "hashes.json",
            (
                json.dumps(
                    {
                        k: digest(gzip.decompress(v) if k.endswith(".gz") else v)
                        for k, v in files.items()
                    },
                    indent=2,
                )
                + "\n"
            ).encode(),
        )


def load(directory=DATA):
    root = Path(directory)
    hashes = json.loads((root / "hashes.json").read_text())
    rows = []
    for name in ["options.csv.gz", "futures.csv", "estr.csv"]:
        b = (root / name).read_bytes()
        plain = gzip.decompress(b) if name.endswith(".gz") else b
        if digest(plain) != hashes[name]:
            raise ValueError("Market file failed SHA-256: " + name)
        rows.append(unpack(plain))
    return rows


def read_download(stream, detail):
    """Display bytes read after each chunk; the enclosing stage supplies elapsed time."""
    total = stream.headers.get("Content-Length")
    suffix = f"/{int(total) / 1048576:.1f} MiB" if total and total.isdigit() else " MiB"
    payload = bytearray()
    while chunk := stream.read(262144):
        payload.extend(chunk)
        if detail is not None:
            detail(f"{len(payload) / 1048576:.1f}{suffix}")
    return bytes(payload)
