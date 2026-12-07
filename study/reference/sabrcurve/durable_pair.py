"""Two-leg comparisons. The hedge contract and positions use opening data only."""

from datetime import timedelta
import numpy as np
from .benchmark import black, hagan
from .durable_features import SurfaceHistory, opening, frame
from .durable_flow import add_flow, BookFlow
from .confirm_eval import bump_predictions
from .market import iso
from .hedge import FEES

OPTION_CAP = 2.0
MISSING = (np.nan,) * 9


def row_key(d, i):
    return (str(d.series[i]), float(d.k[i]), int(d.c[i]))


def valid_quote(b, a):
    return np.isfinite(b + a) and 0 < b <= a


def select_hedges(d, z, book):
    by = {}
    for i in np.flatnonzero(~d.held & (abs(z) <= 1.5)):
        k = row_key(d, i)
        bar = book.get(k, MISSING)
        volume, oi, b, a = bar[4:8]
        if not valid_quote(b, a) or not (volume >= 1 and oi > 0):
            continue
        spread = a - b
        mid = (a + b) / 2.0
        score = (
            np.log1p(volume)
            + 0.25 * np.log1p(oi)
            - 2 * np.log1p(spread / (0.5 + 0.02 * mid))
            - 0.5 * abs(z[i])
        )
        rank = (score, -k[1], -k[2])
        if k[0] not in by or rank > by[k[0]][0]:
            by[k[0]] = (rank, i)
    return {k: j for k, (_, j) in by.items()}


def greeks(d, params, fine):
    al = np.empty(len(d.k))
    ga = np.empty_like(al)
    for name, par in params.items():
        mask = d.series == name
        f = d.f[mask][0]
        k = d.k[mask]
        t = d.t[mask][0] / 365.0
        side = d.c[mask]
        a, rho, nu = par

        def val(f2, a2):
            return black(
                f2, k, t, hagan(f2, k, t, a2 * (f2 / f) ** (-0.5), 0.5, rho, nu), side
            )

        price = val(f, a)

        def diff(scale):
            dv = a * 1e-4 * scale
            s = f * 8e-4 * scale
            return np.vstack(
                (
                    (val(f, a + dv) - val(f, a - dv)) / (2 * dv),
                    (val(f + s, a) + val(f - s, a) - 2 * price) / (s * s),
                )
            )

        value = (4 * diff(0.25) - diff(0.5)) / 3 if fine else diff(1.0)
        al[mask], ga[mask] = value
    return al, ga


def covariance_loading(hist, term, hedge):
    item = hist.last_scenarios.get(int(term))
    if item is None:
        return None
    ids, marks, steps, w = item
    j = np.flatnonzero(ids == hedge)
    if len(j) != 1:
        return None
    den = w @ (steps * steps)
    if den < 1e-12:
        return None
    direction = marks @ (w * steps) / den
    resid = marks - direction[:, None] * steps
    rb = resid[j[0]]
    vr = w @ (rb * rb)
    if vr < 1e-14:
        return None
    return {int(i): v for i, v in zip(ids, (resid @ (w * rb)) / vr)}


def design(d, marks, par, q, hist, book, fine):
    z = q.tree[:, 7]
    mapping = select_hedges(d, z, book)
    al, ga = greeks(d, par, fine)
    result = []
    for name, j in mapping.items():
        use = np.flatnonzero((d.series == name) & (np.arange(len(d.k)) != j))
        if not len(use):
            continue
        bar = book[row_key(d, j)]
        bid, ask = bar[6:8]
        cov = covariance_loading(hist, d.t[j], j)
        vratio = np.clip(al[use] / max(1e-8, al[j]), 0.0, OPTION_CAP)
        gratio = np.clip(ga[use] / max(1e-9, ga[j]), 0.0, OPTION_CAP)
        cratio = (
            np.clip([cov.get(int(i), v) for i, v in zip(use, vratio)], 0.0, OPTION_CAP)
            if cov
            else vratio
        )
        pratio = np.clip(marks[use, 0] / max(marks[j, 0], 1.0), 0.0, OPTION_CAP)
        moneyness = z[use]
        zd = np.clip(moneyness - z[j], -4, 4)
        g = np.exp(-0.5 * np.minimum(moneyness**2, 60))
        near = np.exp(-abs(zd))
        cost = (ask - bid + 0.8 + 0.002 * (bid + ask) / 2) / max(1.0, (bid + ask) / 2)
        v = q.tree[use, 9]
        atm = q.tree[use, 10]
        same = (d.c[use] == d.c[j]).astype(float)
        ca = q.anchors[use]
        ch = q.anchors[j]
        av = np.column_stack(
            [
                vratio,
                gratio,
                cratio,
                pratio,
                vratio * near,
                vratio * same,
                vratio * np.clip(cost * 5, 0, 3),
                vratio * np.clip(zd, -2, 2),
                vratio * zd**2 / 4,
                vratio * np.log(d.t[use] / 10),
                vratio * (atm - 0.24) * 4,
                vratio * np.clip((v / q.tree[j, 9]) - 1, -1, 1),
                vratio * g,
                (vratio - cratio) * same,
                vratio * (q.tree[use, -2] - q.tree[j, -2]) / 5,
            ]
        )
        fbase = np.column_stack(
            [
                np.ones(len(use)),
                g,
                ca[:, 0] - ca[:, 1],
                g * zd,
                g * (1 - same),
                ca[:, 5] - ca[:, 0],
                (ca[:, 0] - vratio * ch[0]),
                g * np.log(d.t[use] / 10),
                g * (atm - 0.24) * 4,
            ]
        )
        # Tree variables contain only marks computed on nonreserved strikes, coordinates and liquidity.
        feat = np.column_stack(
            [
                av,
                fbase,
                z[use],
                np.full(len(use), z[j]),
                ca[:, 0],
                ca[:, 1],
                ca[:, 5],
                v,
                atm,
                same,
                np.full(len(use), cost),
                q.tree[use, -2:],
            ]
        )
        result.append(
            (
                use,
                j,
                ca,
                np.tile(ch, (len(use), 1)),
                av,
                fbase,
                feat,
                np.full(len(use), cost),
            )
        )
    return result


def build_pairs(
    panel,
    root,
    backend,
    progress,
    fine=False,
    frames_out=None,
    history=None,
    exit_audit=None,
    quote_audit=None,
):
    source = BookFlow(root)
    hist = history if history is not None else SurfaceHistory()
    hist.collect_pairs = True
    parts = []
    counts = []
    with progress.stage(
        "Deux instruments | "
        + ("Richardson" if fine else "dérivées standard")
        + " | choix au départ et règlement aux fourchettes",
        len(panel),
    ) as up:
        for no, (d, b, par, info) in enumerate(panel, 1):
            if fine:
                b = (
                    4 * bump_predictions(d, par, 0.25) - bump_predictions(d, par, 0.5)
                ) / 3.0
            book = source.day(d.date)
            quote = add_flow(d, b, info, opening(d, b, par, info, hist, backend), book)
            if frames_out is not None:
                frames_out.append(frame(d, quote))
            chosen = design(d, b, par, quote, hist, book, fine)
            use_day = np.isfinite(d.change + d.future_move)
            picked = sum(int(np.sum(d.held[ids] & use_day[ids])) for ids, *_ in chosen)
            total = int(np.sum(d.held & use_day))
            next_date = (iso(d.date) + timedelta(days=1)).strftime("%Y%m%d")
            future = source.day(next_date) if chosen and use_day.any() else {}
            included = 0
            exit_ask_only = 0
            for ids, j, ca, ch, av, fb, feat, cost in chosen:
                key = row_key(d, j)
                b0, a0 = book[key][6:8]
                next_bar = future.get(key, MISSING)
                if exit_audit is not None or quote_audit is not None:
                    arguments = (
                        d,
                        ids,
                        j,
                        ca,
                        ch,
                        av,
                        fb,
                        feat,
                        cost,
                        book[key],
                        next_bar,
                        use_day,
                    )
                    if exit_audit is not None:
                        exit_audit.record(*arguments)
                    if quote_audit is not None:
                        quote_audit.record(*arguments, books=(book, future))
                b1, a1 = next_bar[6:8]
                if not valid_quote(b1, a1):
                    if np.isfinite(a1) and a1 > 0 and (not np.isfinite(b1) or b1 <= a1):
                        exit_ask_only += int(np.sum(d.held[ids] & use_day[ids]))
                    continue
                ok = use_day[ids]
                use = ids[ok]
                n = len(use)
                if not n:
                    continue
                F = d.f[use]
                mid0 = (a0 + b0) / 2
                mid1 = (a1 + b1) / 2
                spr = 1e4 * ((a0 - b0) + (a1 - b1)) / 2 / F
                fee = 1e4 * (0.8 + 0.001 * (b0 + a1)) / F
                trade = (mid1 - mid0) * 1e4 / F
                included += int(d.held[use].sum())
                strict = (
                    np.sum(
                        (~d.held)
                        & (d.series == key[0])
                        & (abs(np.log(d.k / d.f)) <= 0.06)
                    )
                    >= 8
                )
                parts.append(
                    dict(
                        date=np.full(n, d.date),
                        series=np.full(n, key[0]),
                        strike=d.k[use],
                        hedge_strike=np.full(n, key[1]),
                        hedge_side=np.full(n, key[2]),
                        side=d.c[use],
                        held=d.held[use],
                        strict=np.full(n, strict),
                        y=1e4 * d.change[use] / F,
                        move=1e4 * d.future_move / F + np.zeros(n),
                        fee=FEES * d.front / F,
                        option_mid=trade,
                        spread=spr,
                        option_fee=fee,
                        ca=ca[ok],
                        ch=ch[ok],
                        av=av[ok],
                        fb=fb[ok],
                        tree=feat[ok],
                        cost=cost[ok],
                    )
                )
            counts.append(
                dict(
                    date=d.date,
                    eligible=total,
                    opening_choice=picked,
                    paired=included,
                    missing_open=total - picked,
                    exit_ask_only=exit_ask_only,
                    exit_no_valid_ask=picked - included - exit_ask_only,
                )
            )
            up(no, d.date)
    if not parts:
        return None, counts
    return {k: np.concatenate([d[k] for d in parts]) for k in parts[0]}, counts
