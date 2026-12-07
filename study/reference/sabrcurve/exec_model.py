"""Finite-horizon hedges on executable quotes, and matched Bartlett controls."""

import json
import numpy as np
from .dataio import DATA
from .floor_model import opening_inputs, positions as old_positions
from .quoted import option_fee, usable_side
from .quoted_futures import tx_cashflow

OLD_RULE = json.loads((DATA / "floor_fitted.json").read_text())["rules"][
    "bartlett_flexible"
]
NODES = np.array([0.19, 0.57, 1.00, 1.50, 2.15, 3.30, 5.0])
WEIGHTS = np.array([0.27, 0.26, 0.21, 0.15, 0.085, 0.022, 0.003])


def bounded(x, limit=2.0):
    return np.clip(np.nan_to_num(x, nan=0.0), -limit, limit)


def native_delta(d, j, refined, horizon, device):
    def get(key):
        return d[key] if j is None else d["h_" + key][:, j]

    vol = get("iv")
    z = get("z")
    term = d["days"] / 365.0
    dn = get("fine_delta" if refined else "delta")
    leverage = np.clip(
        (dn - get("classic"))
        / np.maximum(0.015, np.exp(-0.5 * z * z) * np.sqrt(term / (2 * np.pi))),
        -8,
        8,
    )
    opts = np.column_stack(
        (
            get("strike") / d["forward"],
            np.maximum(d["days"] - horizon, 0) / 365,
            vol,
            leverage,
            get("mark") / d["forward"],
        )
    )
    sig_level = np.clip(np.round(d["atm"] / 0.025), 2, 60).astype(int)
    result = np.empty(len(term))
    for level in np.unique(sig_level):
        use = sig_level == level
        r = NODES * level * 0.025 * np.sqrt(horizon / 252)
        up, down = np.expm1(r), np.expm1(-r)
        shocks = np.column_stack(
            (r, np.exp(r), np.exp(-r), WEIGHTS * up, WEIGHTS * down)
        )
        den = np.array([WEIGHTS @ (up * up), WEIGHTS @ (down * down)])
        n = int(use.sum())
        dw = np.zeros((n, len(r)))
        out = np.empty((n, 2))
        device.run(
            "scenario",
            [
                n,
                len(r),
                np.ascontiguousarray(opts[use]),
                np.ascontiguousarray(get("side")[use], np.int32),
                shocks,
                dw,
                den,
                out,
            ],
            {7},
            n,
        )
        result[use] = out[:, 1]
    return result


def state(d, j, horizon, device, *, refined=False, target_native=None):
    def ix(k):
        return d["h_" + k][:, j]

    c, side = d["side"], ix("side")
    f = d["forward"]
    sig = np.maximum(0.0025, d["atm"] * np.sqrt(horizon / 252.0)) * f
    ds = d["fine_delta" if refined else "delta"]
    dh = ix("fine_delta" if refined else "delta")
    vg = "fine_vega" if refined else "vega"
    qr = np.clip(d[vg] / np.maximum(ix(vg), 1e-8), 0, 2)
    tb = d["bid"]
    ta = d["ask"]
    hb = ix("bid")
    ha = ix("ask")
    oldfee = (ha - hb + option_fee(ha, hb)) / np.maximum(1, (ha + hb) / 2)
    q0 = qr / (1 + 2 * oldfee)
    h0 = np.clip(ds - q0 * dh, -3, 3)
    fields = dict(
        side=c,
        hedge_side=side,
        days=d["days"],
        forward=f,
        tx_open=d["tx0"],
        target_bid_open=tb,
        target_ask_open=ta,
        hedge_bid_open=hb,
        hedge_ask_open=ha,
        q_bartlett=q0,
        h_bartlett=h0,
        ds=ds,
        dh=dh,
        zt=d["z"],
        zh=ix("z"),
        atm=d["atm"],
        vh=ix("iv"),
        nu=ix("nu"),
        rho=ix("rho"),
        mark_t=d["mark"],
        mark_h=ix("mark"),
        black_ds=d["classic"],
        black_dh=ix("classic"),
    )
    for key in ("sim_var", "sim_cross", "sim_ds", "sim_dh", "sim_mt", "sim_mh"):
        fields[key] = np.full(len(ds), np.nan)
    base = opening_inputs(fields)
    old_h, old_q = old_positions(base, OLD_RULE["rule"], OLD_RULE["coefficients"])
    val = np.maximum(base["non_delta"] * 4.0, 0.25)
    prior = np.clip(
        (qr * val**2 - base["ct"] * base["ch"]) / (val**2 + base["ch"] ** 2), 0, 2
    )
    sign = np.sign(h0)
    last = d["tx_last"]
    midpoint = np.where(
        usable_side(d["tx_bid0"], d["tx_ask0"], "bid")
        & usable_side(d["tx_ask0"], d["tx_bid0"], "ask"),
        (d["tx_bid0"] + d["tx_ask0"]) / 2,
        last,
    )
    spread = bounded((d["tx_ask0"] - d["tx_bid0"]) / sig, 2)

    def cost(x):
        return x / (1 + np.abs(x))

    def leg_ratio(actual, model):
        return bounded((actual - model) / np.maximum(1.0, model))

    tm = np.maximum(1.0, d["mark"])
    hm = np.maximum(1.0, ix("mark"))
    tb = np.where(usable_side(tb, ta, "bid"), tb, 0.0)
    target_ratio = leg_ratio(tb, tm)
    hedge_ratio = leg_ratio(ha, hm)
    rel_ask = leg_ratio(ta, tm)
    rel_bid = leg_ratio(hb, hm)
    tg = bounded((ta - tb) / sig, 4)
    hg = bounded((ha - hb) / sig, 4)
    deficit = bounded((ta - tm + 0.5 * (ta - tb)) / sig, 4)
    deficit_h = bounded((hm - hb + 0.5 * (ha - hb)) / sig, 4)
    fd = bounded((midpoint - d["tx0"]) / sig)
    parity = bounded((f - d["tx0"]) / sig)
    ret = bounded((last - d["tx_open"]) / sig)
    loc = bounded(
        (2 * last - d["tx_high"] - d["tx_low"])
        / np.maximum(d["tx_high"] - d["tx_low"], 1)
    )
    vr = bounded((d["tx_high"] - d["tx_low"]) / sig, 4)
    away = bounded((last - midpoint) / sig)
    bd = np.where(np.isfinite(d["bid_delta"]), d["bid_delta"] - ds, 0.0)
    ad = np.where(np.isfinite(ix("ask_delta")), ix("ask_delta") - dh, 0.0)
    nd = (
        native_delta(d, None, refined, horizon, device)
        if target_native is None
        else target_native
    )
    nh = native_delta(d, j, refined, horizon, device)
    g = np.exp(-0.5 * d["z"] ** 2)
    nt = bounded((d["neighbor_bid"] - tb) / tm)
    na = bounded((ix("neighbor_ask") - ha) / hm)
    age_t = bounded((d["last"] - tm) / sig)
    age_h = bounded((ix("last") - hm) / sig)
    reg = bounded(np.log(d["atm"] / 0.20), 1.7)
    mny = bounded(d["z"])
    days = bounded(np.log(d["days"] / 10) / 2.0)
    match = (c == side).astype(float)
    # Interpretable option loading, common to the control and the candidate.
    Q = np.column_stack(
        (
            np.ones(len(ds)),
            base["ct_w"],
            base["ch_w"],
            base["ct_w"] * base["ch_w"],
            days,
            reg,
            match - 0.5,
            base["gt"] - np.exp(-0.5 * ix("z") ** 2),
            bounded(d["z"] - ix("z")),
            target_ratio,
            hedge_ratio,
            rel_ask,
            rel_bid,
            nt,
            na,
            age_t,
            age_h,
            tg * hg,
            cost(spread * 10),
            d["rho"],
            cost(abs(away) * 4),
            np.clip(np.log1p(ix("volume")) / 6, 0, 1.5),
        )
    )
    Q *= qr[:, None] * (0.25 + 0.75 / (1 + (base["ch"] / val) ** 2))[:, None]
    txbase = ds - prior * dh
    B = np.column_stack(
        (
            txbase,
            txbase * cost(spread * 12),
            txbase * cost(tg + hg),
            txbase * cost(abs(fd) * 5),
            txbase * cost(np.abs(parity)),
            txbase * cost(vr),
            txbase * reg,
        )
    )
    D = np.column_stack(
        (
            g,
            g * c,
            g * mny,
            g * days,
            g * reg,
            g * d["rho"],
            nd - ds,
            prior * (nh - dh),
            bd,
            prior * ad,
            ds * target_ratio,
            prior * dh * hedge_ratio,
            g * cost(tg),
            g * cost(hg),
            deficit * fd,
            deficit * ret,
            deficit * loc,
            deficit * parity,
            deficit * away,
            prior * deficit_h * fd,
            prior * deficit_h * parity,
            fd,
            ret,
            loc,
            parity,
            away,
            age_t,
            nt * g,
            na * g * prior,
            nd * cost(tg),
            ds * rel_ask,
            dh * prior * rel_bid,
            g * match * c,
        )
    )
    # These arrays are all determined by the opening quotes.
    et = 0.55 * d["bid_fast"] + 0.45 * d["bid_slow"]
    eh = 0.55 * ix("ask_fast") + 0.45 * ix("ask_slow")
    history = np.column_stack(
        (
            et,
            eh,
            d["bid_down"],
            d["bid_up"],
            ix("ask_down"),
            ix("ask_up"),
            d["bid_drift"],
            ix("ask_drift"),
            et * np.abs(mny),
            eh * days,
        )
    )
    Q = np.column_stack((Q, qr[:, None] * history))
    B = np.column_stack((B, txbase[:, None] * history[:, [0, 1, 6, 7]]))
    D = np.column_stack(
        (D, history, prior[:, None] * history, history[:, [0, 1, 2, 3]] * tg[:, None])
    )
    return dict(
        empirical_t=ds + et,
        empirical_h=dh + eh,
        ds=ds,
        dh=dh,
        prior=prior,
        sign=sign,
        Q=bounded(Q, 10),
        B=bounded(B, 8),
        D=bounded(D, 8),
        nd=nd,
        nh=nh,
        trad_t=bounded(ds * (1 + target_ratio)),
        trad_h=bounded(dh * (1 + hedge_ratio)),
        sig=sig * 1e4 / f,
        old_h=old_h,
        old_q=old_q,
        base_h=sign * np.clip(sign * txbase, 0, 3),
    )


def cash(d, j, sign):
    f = d["forward"]
    buy, sell = d["ask"], d["bid1"]
    hb, ha = d["h_bid"][:, j], d["h_ask1"][:, j]
    b0, a0, b1, a1 = (d[k] for k in ("tx_bid0", "tx_ask0", "tx_bid1", "tx_ask1"))
    pos = usable_side(b0, a0, "bid") & usable_side(a1, b1, "ask")
    neg = usable_side(a0, b0, "ask") & usable_side(b1, a1, "bid")
    ok = np.isfinite(sell + buy + hb + ha) & ((sign <= 0) | pos) & ((sign >= 0) | neg)
    u = tx_cashflow(sign, b0, a0, b1, a1) * sign
    money = (
        np.column_stack(
            (sell - buy - option_fee(buy, sell), u, hb - ha - option_fee(hb, ha))
        )
        * 1e4
        / f[:, None]
    )
    return money, ok


def grid():
    result = []
    for choice in range(5):
        for fam in (
            "bartlett",
            "cost_bartlett",
            "risk_bartlett",
            "micro",
            "finite",
            "quoted",
            "hybrid",
            "risk",
            "risk_micro",
            "empirical",
            "empirical_risk",
        ):
            for ridge in (0.06, 0.5):
                for memory in ("fixed", "rolling"):
                    for weight in ("raw", "scaled"):
                        result.append(
                            dict(
                                choice=choice,
                                family=fam,
                                ridge=ridge,
                                memory=memory,
                                weight=weight,
                            )
                        )
    return result


def basis(s, fam):
    q = s["prior"]
    dh = s["dh"]
    ds = s["ds"]
    if fam == "risk_bartlett":
        q = s["scenario_bq"]
    if fam in ("risk", "risk_micro"):
        q = s["scenario_q"]
        ds = s["scenario_h"] + dh * q
    if fam in ("empirical", "empirical_risk"):
        ds, dh = s["empirical_t"], s["empirical_h"]
        if fam == "empirical_risk":
            q = s["scenario_q"]
    if fam == "finite":
        ds, dh = s["nd"], s["nh"]
    if fam == "quoted":
        ds, dh = 0.5 * (ds + s["trad_t"]), 0.5 * (dh + s["trad_h"])
    H = s["B"]
    if fam == "bartlett":
        H = H[:, :0]
    elif fam in (
        "micro",
        "finite",
        "quoted",
        "hybrid",
        "risk_micro",
        "empirical",
        "empirical_risk",
    ):
        H = np.column_stack((H, s["D"]))
    if fam == "hybrid":
        weight = np.clip(s["sig"] / 100.0 - 1.0, -0.8, 2.5)
        H = np.column_stack(
            (
                H,
                s["D"][:, :14] * weight[:, None],
                s["D"][:, 14:25] * np.abs(s["ds"])[:, None],
            )
        )
    return ds, dh, q, s["Q"], H, s["sign"]


def policy(b, theta):
    ds, dh, q, Q, H, s = b
    k = Q.shape[1]
    q = np.clip(q + Q @ theta[:k], 0, 2)
    raw = ds - dh * q + H @ theta[k:]
    return s * np.clip(s * raw, 0, 3), q


def fit(s, c, mask, spec):
    ds, dh, q, Q, H, sg = basis({k: v[mask] for k, v in s.items()}, spec["family"])
    t, u, v = c[mask].T
    h = sg * np.clip(sg * (ds - q * dh), 0, 3)
    live = (sg * (ds - q * dh) > 0).astype(float)
    X = np.column_stack((Q * (v - live * u * dh)[:, None], H * (u * live)[:, None]))
    scale = 1.0 / np.maximum(s["sig"][mask], 22.0)
    if spec["weight"] == "raw":
        scale = np.full(len(t), 0.01)
    A = X * scale[:, None]
    y = (t + h * u + q * v) * scale
    cov = A.T @ A
    shrink = spec["ridge"] * np.maximum(cov.diagonal(), len(t) * 1e-6)
    theta = np.linalg.solve(cov + np.diag(shrink), -A.T @ y)
    # One constrained Gauss-Newton improvement on the actual clipped trading loss.
    b = ds, dh, q, Q, H, sg
    fitted, oq = policy(b, theta)
    rh = ds - oq * dh + H @ theta[Q.shape[1] :]
    rq = q + Q @ theta[: Q.shape[1]]
    active = (sg * rh > 0) & (sg * rh < 3)
    active_q = (rq >= 0) & (rq <= 2)
    J = (
        np.column_stack(
            (Q * (active_q * (v - active * u * dh))[:, None], H * (active * u)[:, None])
        )
        * scale[:, None]
    )
    e = (t + fitted * u + oq * v) * scale
    step = np.linalg.solve(J.T @ J + np.diag(shrink), -J.T @ e - shrink * theta)
    old = e @ e + shrink @ (theta**2)
    for fraction in (1.0, 0.5, 0.25):
        new = theta + fraction * step
        nh, nq = policy(b, new)
        e = (t + nh * u + nq * v) * scale
        if e @ e + shrink @ (new**2) <= old:
            return new
    return theta
