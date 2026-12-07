"""Matched joint repricing of both options and the TX under finite price and volatility shocks."""

import numpy as np
from .durable_features import native_surface
from .exec_model import NODES, WEIGHTS
from .quoted import option_fee

R_NODES = np.repeat(NODES, 3)
V_NODES = np.tile([-np.sqrt(2.0), 0.0, np.sqrt(2.0)], len(NODES))
HALF_W = np.repeat(WEIGHTS, 3) * np.tile([0.25, 0.5, 0.25], len(NODES))
WEIGHT = np.tile(HALF_W * 0.5, 2)


def option_scenarios(d, j, horizon, backend, refined):
    def field(k):
        return d[k] if j is None else d["h_" + k][:, j]

    f = d["forward"]
    k = field("strike") / f
    vol = field("iv")
    side = field("side")
    year = d["days"] / 365.0
    # Match the instantaneous Bartlett leverage when the smile is bumped in forward.
    b = field("fine_delta" if refined else "delta")
    vega = np.exp(-0.5 * field("z") ** 2) * np.sqrt(year / (2 * np.pi))
    slope = np.clip((b - field("classic")) / np.maximum(0.003, vol * vega), -35, 35)
    eta = np.minimum(
        0.55,
        np.sqrt(horizon / 252.0)
        * field("nu")
        * np.sqrt(np.maximum(0, 1 - field("rho") ** 2)),
    )
    levels = np.clip(np.rint(d["atm"] / 0.025), 2, 60).astype(int)
    term = np.maximum(0, d["days"].astype(int) - horizon)
    code = levels * 64 + term
    order = np.argsort(code, kind="stable")
    runs = np.split(order, np.flatnonzero(np.diff(code[order])) + 1)
    prices = np.empty((len(f), len(WEIGHT)))
    for ids in runs:
        a = ids[0]
        step = R_NODES * levels[a] * 0.025 * np.sqrt(horizon / 252.0)
        shifts = np.clip(
            slope[ids, None] * step + eta[ids, None] * V_NODES, -0.75, 0.75
        )
        plus, minus = native_surface(
            backend,
            k[ids],
            side[ids],
            term[a] / 365,
            vol[ids],
            np.zeros(len(ids)),
            np.zeros(len(ids)),
            step,
            shifts,
        )
        prices[ids] = np.column_stack((plus, minus)) * f[ids, None]
    return prices


def minimum(tt, uu, vv, uv, tu, tv, h, q):
    return tt + uu * h * h + vv * q * q + 2 * (uv * h * q + tu * h + tv * q)


def constrained_moments(t, u, v, ds, dh, sign):
    def dot(a, b):
        return (a * b) @ WEIGHT

    tt, uu, vv, uv, tu, tv = (
        dot(t, t),
        dot(u, u),
        dot(v, v),
        dot(u, v),
        dot(t, u),
        dot(t, v),
    )
    lower = np.minimum(0, 3 * sign)
    upper = np.maximum(0, 3 * sign)

    def clamp(x):
        return np.clip(x, lower, upper)

    u_safe = np.maximum(uu, 1e-10)
    v_safe = np.maximum(vv, 1e-10)
    det = np.maximum(uu * vv - uv**2, 1e-10)
    cand = []

    def save(h, q):
        cand.append((minimum(tt, uu, vv, uv, tu, tv, h, q), h, q))

    q = np.clip((uv * tu - uu * tv) / det, 0, 2)
    save(clamp(-(tu + q * uv) / u_safe), q)
    for q in (np.zeros(len(ds)), np.full(len(ds), 2.0)):
        save(clamp(-(tu + q * uv) / u_safe), q)
    for h in (lower, upper):
        save(h, np.clip(-(tv + uv * h) / v_safe, 0, 2))

    def best():
        a = np.array(cand)
        jj = np.argmin(a[:, 0], axis=0)
        jj2 = np.arange(len(ds))
        return [a[jj, k, jj2] for k in (1, 2, 0)]

    joint = best()
    # For canonical Bartlett, h is the projection of ds - q*dh. Its loss is quadratic between kinks.
    cand.clear()
    straight = np.clip(
        -(tv - dh * tu + ds * (uv - dh * uu))
        / np.maximum(vv - 2 * dh * uv + dh**2 * uu, 1e-10),
        0,
        2,
    )
    knots = [np.zeros(len(ds)), np.full(len(ds), 2.0), straight]
    for h in (lower, upper):
        combo = np.divide(ds - h, dh, out=np.zeros_like(ds), where=np.abs(dh) > 1e-10)
        knots.extend((np.clip(combo, 0, 2), np.clip(-(tv + h * uv) / v_safe, 0, 2)))
    for q in knots:
        save(clamp(ds - q * dh), q)
    return (*joint, *best())


def risk(d, j, s, target, hedge, horizon):
    res = []
    for start in range(0, len(target), 4096):
        m = slice(start, start + 4096)
        f = d["forward"][m, None]
        cp = target[m]
        hp = hedge[m]
        mt = np.maximum(1, d["mark"][m, None])
        mh = np.maximum(1, d["h_mark"][m, j, None])
        ba = d["bid"][m, None]
        ta = d["ask"][m, None]
        hb = d["h_bid"][m, j, None]
        ha = d["h_ask"][m, j, None]
        ba = np.where((ba > 0) & (ba <= ta), ba, 0.0)
        # Closing quotes mix an additive displacement and a displacement proportional to scenario premium.
        ct = np.clip(mt - ba, -0.5 * mt, mt)
        ch = np.clip(ha - mh, -0.5 * mh, 4 * mh)
        tb = np.maximum(0.05, cp - ct * (0.4 + 0.6 * np.clip(cp / mt, 0, 4)))
        he = np.maximum(0.05, hp + ch * (0.4 + 0.6 * np.clip(hp / mh, 0, 4)))
        sign = s["sign"][m]
        sg = sign[:, None]
        bf, af = d["tx_bid0"][m, None], d["tx_ask0"][m, None]
        valid = np.isfinite(bf + af) & (bf > 0) & (af >= bf)
        mid = np.where(valid, (af + bf) / 2, d["tx0"][m, None])
        half = np.where(valid, 0.5 * (af - bf), 0.0001 * f)
        level = np.clip(np.rint(d["atm"][m, None] / 0.025), 2, 60) * 0.025
        ret = level * np.sqrt(horizon / 252.0) * np.r_[R_NODES, -R_NODES]
        ff = (0.65 * mid + 0.35 * d["tx0"][m, None]) * np.exp(ret)
        entry = np.where(sg >= 0, bf, af)
        entry = np.where(np.isfinite(entry) & (entry > 0), entry, mid - sg * half)
        close = ff + sg * half
        u = (
            np.where(
                sg == 0, 0.0, entry - close - sg * (0.3 + 0.00002 * (entry + close))
            )
            * 10000
            / f
        )
        t = (tb - ta - option_fee(tb, ta)) * 10000 / f
        v = (hb - he - option_fee(hb, he)) * 10000 / f
        res.append(np.array(constrained_moments(t, u, v, s["ds"][m], s["dh"][m], sign)))
    return np.concatenate(res, axis=1)


def combine(source, choice):
    if len(source) != 3:
        raise ValueError("Three physical hedge instruments required")
    return (
        np.choose(choice, source)
        if np.ndim(source[0]) == 1
        else np.stack(source)[choice, np.arange(len(choice))]
    )


def extend(d, pack, horizon, device, refined, progress):
    with progress.stage(
        "TXO | risque conjoint et sélection à la première clôture", 4
    ) as up:
        target = option_scenarios(d, None, horizon, device, refined)
        up(1, "cible")
        for j in range(3):
            s = pack["state"][j]
            hedge = option_scenarios(d, j, horizon, device, refined)
            h, q, r, hb, qb, rb = risk(d, j, s, target, hedge, horizon)
            s.update(
                scenario_h=h,
                scenario_q=q,
                scenario_risk=r,
                scenario_bh=hb,
                scenario_bq=qb,
                scenario_brisk=rb,
            )
            up(j + 2, ("liquide", "voisine", "spread")[j])
    pack["index"] = [np.full(len(target), j, dtype=np.int8) for j in range(3)]
    for key in ("scenario_risk", "scenario_brisk"):
        chosen = np.argmin(np.stack([s[key] for s in pack["state"][:3]]), axis=0)
        pack["state"].append(
            {
                k: combine([s[k] for s in pack["state"][:3]], chosen)
                for k in pack["state"][0]
            }
        )
        for k in ("cash", "ok"):
            if k in pack:
                pack[k].append(combine(pack[k][:3], chosen))
        pack["index"].append(chosen.astype(np.int8))
    return pack
