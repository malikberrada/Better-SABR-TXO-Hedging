"""Download pinned exchange extracts, reproduce rule selection, and evaluate frozen predictions."""

import gzip
import json
import time
from http.client import IncompleteRead
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.request import Request, urlopen

from threadpoolctl import threadpool_limits

from .backend import select
from .confirm_data import futures_info, logical_baseline, month_panel, months
from .confirm_eval import evaluate, save_json, summarize
from .dataio import DATA, atomic, digest, load
from .history import history_url
from .market import prepare

ENDPOINT = "20250731"
SAMPLES = ("original", "historical", "august", "october", "train_fit", "train_held")
WINDOWS = {
    "historical": ("202508", "202607", "202406", "202507"),
    "august": ("202608", "202608", "202507", "202607"),
    "october": ("202610", "202610", "202509", "202609"),
}


def history_address(m, kind):
    url = history_url(m, kind)
    # Pin the December query to the original capture date, even from a later year.
    return url[:-2] + "04" if m == "202612" else url


def fetch(root, names, jobs, progress, manifest=None):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    if manifest is None:
        manifest = json.loads((DATA / "confirmation_sources.json").read_text())[
            "sha256"
        ]

    def get(name):
        p = root / name
        expected = manifest[name]
        if p.is_file() and digest(p.read_bytes()) == expected:
            return name + " | cache"
        kind, m = name.removesuffix(".csv").split("_")
        for attempt in range(3):
            try:
                req = Request(
                    history_address(m, kind),
                    headers={"User-Agent": "sabrcurve-research/0.3"},
                )
                with urlopen(req, timeout=75) as src:
                    parts = bytearray()
                    while chunk := src.read(262144):
                        parts.extend(chunk)
                        with lock:
                            up(finished[0], f"{name} | {len(parts) / 1048576:.1f} MiB")
                if digest(parts) != expected:
                    if attempt < 2:
                        with lock:
                            up(
                                finished[0],
                                f"{name} | empreinte différente, nouvel essai {attempt + 2}/3",
                            )
                        time.sleep(1 + attempt)
                        continue
                    raise ValueError(
                        "SHA-256 différent de la capture de référence pour " + name
                    )
                atomic(p, parts)
                return name
            except (OSError, IncompleteRead):
                if attempt == 2:
                    raise
                time.sleep(1 + attempt)

    from threading import RLock

    lock = RLock()
    finished = [0]
    with progress.stage(
        "TAIFEX | téléchargement et vérification SHA-256", len(names)
    ) as up:
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            for done in as_completed([pool.submit(get, k) for k in sorted(names)]):
                name = done.result()
                with lock:
                    finished[0] += 1
                    up(finished[0], name)
    return {name: manifest[name] for name in names}


def panel_job(args):
    root, m, last = args
    with threadpool_limits(limits=1, user_api="blas"):
        return m, month_panel(root, m, last)


def panels(root, start, end, jobs, progress):
    ms = months(start, end)
    result = {}
    with progress.stage(
        f"TXO {start}–{end} | lectures et calibrages SABR par échéance", len(ms)
    ) as up:
        if jobs == 1 or len(ms) == 1:
            for i, m in enumerate(ms):
                result[m] = month_panel(root, m, end)
                up(i + 1, m)
        else:
            with ProcessPoolExecutor(max_workers=jobs) as pool:
                work = [pool.submit(panel_job, (root, m, end)) for m in ms]
                for i, item in enumerate(as_completed(work), 1):
                    m, rows = item.result()
                    result[m] = rows
                    up(i, m)
    return [row for m in ms for row in result[m]]


def original_panel(root):
    opt, fut, _ = load(DATA)
    expiry = json.loads((DATA / "sources.json").read_text())["expiries"]
    info = futures_info(root, ("202611", "202612"))
    return [
        (d, *logical_baseline(d), info[d.date])
        for d in prepare(opt, fut, expiry)
        if d.date >= "20261116"
    ]


def sources_for(period):
    return {f"{kind}_{m}.csv" for m in period for kind in ("opt", "fut")}


def pinned_rules():
    result = []
    for rule, protocol in [
        ("confirmation_rule", "confirmation_protocol"),
        ("wing_rule", "wing_protocol"),
    ]:
        obj = json.loads((DATA / (rule + ".json")).read_text())
        if obj["protocol_sha256"] != digest((DATA / (protocol + ".json")).read_bytes()):
            raise ValueError("Rule and protocol mismatch: " + rule)
        result.append(obj)
    closing = json.loads((DATA / "closing_price_protocol.json").read_text())
    for key, name in [
        ("freeze_hedge_sha256", "confirmation_rule"),
        ("freeze_wing_sha256", "wing_rule"),
    ]:
        if closing[key] != digest((DATA / (name + ".json")).read_bytes()):
            raise ValueError("Closing-price protocol does not match the frozen rule")
    return result


def refit(root, out, jobs, progress, backend):
    from .confirm_select import choose_hedge, choose_mixture, choose_price, precompute
    from .wing import choose_wing

    fetch(root, sources_for(months("201901", "202507")), jobs, progress)
    train = panels(root, "201901", "202507", jobs, progress)
    device = select(backend)
    try:
        rec = precompute(train, progress, device)
    finally:
        device.close()
    hedge, linear_grid = choose_hedge(rec, progress)
    mixture, mix_grid = choose_mixture(rec, progress)
    if mixture["score"] < hedge["score"]:
        hedge = mixture
    price, price_grid = choose_price(train, progress)
    rule = dict(
        asof=ENDPOINT,
        first=train[0][0].date,
        last=train[-1][0].date,
        number_of_sessions=len(train),
        protocol_sha256=digest((DATA / "confirmation_protocol.json").read_bytes()),
        price=price,
        hedge=hedge,
    )
    wing = dict(
        price=choose_wing(train, progress),
        asof=ENDPOINT,
        protocol_sha256=digest((DATA / "wing_protocol.json").read_bytes()),
    )
    save_json(out / "refit_rule.json", rule)
    save_json(out / "refit_wing.json", wing)
    save_json(
        out / "development_search.json",
        dict(hedge=linear_grid, mixture=mix_grid, price=price_grid),
    )
    # Tolerate last-bit BLAS differences across platforms while checking model identity.
    import numpy as np

    ref, wref = pinned_rules()
    primary = (
        rule["hedge"]["rule"] == ref["hedge"]["rule"]
        and rule["price"]["width"] == ref["price"]["width"]
        and rule["price"]["weight"] == ref["price"]["weight"]
    )
    coefkey = "experts" if "experts" in ref["hedge"] else "coefficients"
    coef = bool(
        np.allclose(rule["hedge"][coefkey], ref["hedge"][coefkey], rtol=2e-6, atol=2e-8)
    )
    wing_ok = all(
        wing["price"][k] == wref["price"][k] for k in ("width", "weight", "method")
    )
    if not (primary and coef and wing_ok):
        raise ValueError("Refit differs from the reference freeze")
    return dict(
        checked=True,
        training_sessions=len(train),
        cutoff=ENDPOINT,
        rule=rule["hedge"]["rule"],
        wing={k: wing["price"][k] for k in ("method", "width", "weight")},
    )


def october_window(panel):
    from copy import deepcopy

    import numpy as np

    out = []
    for row in panel:
        day = row[0]
        if day.date > "20261019":
            continue
        if day.date == "20261019":
            day = deepcopy(day)
            day.future_move = np.nan
            day.change[:] = np.nan
            row = (day, *row[1:])
        out.append(row)
    return out


def sample_market(sample, root, out, jobs, progress, backend):
    rule, wing = pinned_rules()
    if sample == "original":
        first, last = "202510", "202611"
        names = sources_for(months(first, last)) | {"fut_202612.csv"}
        fetch(root, names, jobs, progress)
        panel = original_panel(root)
        warm = [
            r
            for r in panels(root, first, last, jobs, progress)
            if r[0].date < panel[0][0].date
        ]
    elif sample in WINDOWS:
        first, last, startwarm, endwarm = WINDOWS[sample]
        names = sources_for((*months(first, last), *months(startwarm, endwarm)))
        fetch(root, names, jobs, progress)
        warm = panels(root, startwarm, endwarm, jobs, progress)
        panel = panels(root, first, last, jobs, progress)
    else:
        names = sources_for(months("201901", "202507"))
        fetch(root, names, jobs, progress)
        panel = panels(root, "201901", "202507", jobs, progress)
        warm = []
    if sample == "october":
        panel = october_window(panel)
    full = sample in ("original", "historical", "august", "october")
    device = select(backend)
    try:
        return evaluate(
            panel,
            warm,
            rule,
            progress,
            device,
            output=out / (sample + "_ledger.csv.gz") if full else None,
            full=full,
            held=sample != "train_fit",
            tag=sample,
            wing=wing["price"],
        )
    finally:
        device.close()


def sample_summary(rows, sample, progress):
    with progress.stage(
        "RMSE et bootstrap apparié par blocs de séances",
        2 if sample == "historical" else 1,
    ) as up:
        result = summarize(rows)
        up(1, sample)
        if sample == "historical":
            result["monthly"] = {
                m: summarize([r for r in rows if r["date"].startswith(m)], False)
                for m in months("202508", "202607")
            }
            up(2, "12 mois")
    return result


def run(sample, mode, cache, out, jobs, backend, progress):
    with threadpool_limits(limits=1, user_api="blas"):
        return _run(sample, mode, cache, out, jobs, backend, progress)


def _run(sample, mode, cache, out, jobs, backend, progress):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if not 1 <= jobs <= 32:
        raise ValueError("jobs must be between 1 and 32")
    if mode == "refit":
        return refit(cache, out, jobs, progress, backend)
    names = (
        ("original", "historical", "august", "october")
        if sample == "all"
        else (sample,)
    )
    result = {}
    contiguous = []
    for name in names:
        if mode == "published":
            with progress.stage("Chargement des sommes d’erreurs par séance", 1) as up:
                with gzip.open(
                    DATA / (name + "_confirmation.json.gz"), "rt", encoding="utf-8"
                ) as src:
                    rows = json.load(src)
                up(1, name)
        else:
            rows = sample_market(name, cache, out, jobs, progress, backend)
        if name in ("historical", "august"):
            contiguous.extend(rows)
        save_json(out / (name + "_sessions.json"), rows)
        result[name] = sample_summary(rows, name, progress)
        save_json(out / (name + ".json"), result[name])
    if sample == "all":
        save_json(out / "pooled_year_august.json", summarize(contiguous))
    return {
        name: {
            "hedge": r["hedge_vs_bartlett"],
            "first_price": r["price_vs_sabr"],
            "wing_price": r["wing_price_vs_sabr"],
            "closing_price": r["closing_price_vs_sabr"],
        }
        for name, r in result.items()
    }
