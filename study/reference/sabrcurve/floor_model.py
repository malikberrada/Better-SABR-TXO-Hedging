"""Conditional minimum squared cash-flow hedge using only observable opening inputs."""

from itertools import product
import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtr

from .quoted import option_fee
from .quoted_fit import cost_weights, fit_columns
from .quoted_futures import tx_cashflow

NORMAL_DENSITY = (2 * np.pi) ** -0.5


def slice_state(state, mask):
    return {key: value[mask] for key, value in state.items()}


def cash(rows, fine=False):
    prefix = "fine_" if fine else ""
    h = rows[prefix + "h_bartlett"]
    sign = np.sign(h)
    scale = 10000.0 / rows["forward"]
    future = (
        tx_cashflow(
            sign,
            *(
                rows[k]
                for k in ("tx_bid_open", "tx_ask_open", "tx_bid_close", "tx_ask_close")
            ),
        )
        * scale
        * sign
    )
    buy, sell = rows["target_ask_open"], rows["target_bid_close"]
    hb, ha = rows["hedge_bid_open"], rows["hedge_ask_close"]
    costs = np.column_stack(
        (
            (sell - buy - option_fee(buy, sell)) * scale,
            future,
            (hb - ha - option_fee(hb, ha)) * scale,
        )
    )
    if not np.isfinite(costs).all():
        raise ValueError("Missing executed side or invalid cash flow")
    return costs


def opening_inputs(r, fine=False):
    """Every field read by this function is known before the closing trade of the interval."""
    prefix = "fine_" if fine else ""
    s, h = r["side"], r["hedge_side"]
    f, days, atm = r["forward"], r["days"], r["atm"]
    q0, h0 = r[prefix + "q_bartlett"], r[prefix + "h_bartlett"]
    ds, dh = r[prefix + "ds"], r[prefix + "dh"]
    bid, ask = r["hedge_bid_open"], r["hedge_ask_open"]
    ta, tb = r["target_ask_open"], r["target_bid_open"]
    cw = cost_weights(bid, ask)
    # A missing opposite-side target quote gives a conservative spread estimate for sizing.
    # The actual target purchase is always made at its displayed ask.
    tb = np.where(np.isfinite(tb) & (tb > 0) & (tb <= ta), tb, 0.0)
    ct = ta - tb + option_fee(ta, tb)
    ch = ask - bid + option_fee(ask, bid)
    hc = (ask - bid + option_fee(ask, bid)) / np.maximum(1.0, 0.5 * (ask + bid))
    qr = np.clip(q0 * (1.0 + 2 * hc), 0, 2)
    zt, zh = r["zt"], r["zh"]
    gt, gh = np.exp(-0.5 * zt**2), np.exp(-0.5 * zh**2)
    sig = f * atm / np.sqrt(252.0)
    time = np.sqrt(days / 365.0)
    relvol = np.clip(r["nu"] / np.sqrt(252.0), 0.025, 0.18)
    non_delta = np.hypot(
        0.7071 * gh * NORMAL_DENSITY * sig**2 / (f * r["vh"] * time),
        f * gh * NORMAL_DENSITY * time * r["vh"] * relvol,
    )
    bsd = ndtr(zt) - (s < 0)
    bsh = ndtr(zh) - (h < 0)
    logt = np.clip(np.log(days / 10.0) / 2.0, -1.5, 1.0)
    sm = (s == h).astype(float)
    rs = np.clip(r["rho"], -1.0, 1.0)
    lp = np.clip(np.log(atm / 0.20), -1.5, 1.5)
    ct_r = ct / np.maximum(non_delta, 0.1)
    ch_r = ch / np.maximum(non_delta, 0.1)
    ct_w = ct_r / (1 + ct_r)
    ch_w = ch_r / (1 + ch_r)

    def sx(x):
        return np.clip(x, -2, 2)

    q_basis = np.column_stack(
        (
            np.ones(len(f)),
            ch_w,
            ct_w,
            ch_w * ct_w,
            logt,
            sm - 0.5,
            sx(zt - zh) / 2,
            lp,
            gt - gh,
            rs,
            cw[:, 1],
            sx(abs(zt) - abs(zh)) / 2,
        )
    )
    d_basis = np.column_stack(
        (
            gt,
            gt * s,
            gt * sx(zt),
            gt * logt,
            gt * s * logt,
            gt * lp,
            gt * rs,
            (bsd - ds) * 3,
            gt * ch_w,
            gt * s * ct_w,
            gt * (1 - sm) * s,
            gt * sx(np.log(f / r["tx_open"]) * 100.0),
        )
    )
    simulated = np.isfinite(r["sim_var"]) & (r["sim_var"] > 1e-8)
    sv = np.where(simulated, r["sim_var"], non_delta**2)
    sc = np.where(simulated, r["sim_cross"], qr * non_delta**2)
    sd = np.where(simulated, np.clip(r["sim_ds"], -1.5, 1.5), ds)
    sh = np.where(simulated, np.clip(r["sim_dh"], -1.5, 1.5), dh)
    mt = np.where(simulated, r["sim_mt"], 0.0)
    mh = np.where(simulated, r["sim_mh"], 0.0)
    # Estimated entry slippage against the synchronized fitted surface, plus a half spread on liquidation.
    edge_t = ta - r["mark_t"] + 0.5 * (ta - tb) + option_fee(ta, tb)
    edge_h = r["mark_h"] - bid + 0.5 * (ask - bid) + option_fee(ask, bid)
    edge_t = np.clip(edge_t, -non_delta, ct + 3 * non_delta)
    edge_h = np.clip(edge_h, -non_delta, ch + 3 * non_delta)
    return dict(
        sim_var=sv,
        sim_cross=sc,
        sim_ds=sd,
        sim_dh=sh,
        sim_mt=mt,
        sim_mh=mh,
        edge_t=edge_t,
        edge_h=edge_h,
        s=s,
        h=h,
        ds=ds,
        dh=dh,
        black_delta=bsd,
        black_hedge=bsh,
        classic_ds=r["black_ds"],
        classic_dh=r["black_dh"],
        h0=h0,
        q0=q0,
        cw=cw,
        qr=qr,
        non_delta=non_delta,
        ct=ct,
        ch=ch,
        ct_w=ct_w,
        ch_w=ch_w,
        qbasis=q_basis,
        dbasis=d_basis,
        sig_bp=sig * 10000 / f,
        gt=gt,
        zt=zt,
        zh=zh,
        logt=logt,
        lp=lp,
        sm=sm,
    )


def project(h, h0):
    return np.clip(h, np.where(h0 < 0, -3.0, 0.0), np.where(h0 > 0, 3.0, 0.0))


def published_fit(x, cost):
    t, u, v = cost.T
    cw = x["cw"]
    design = np.column_stack((cw * (x["h0"] * u)[:, None], cw * (x["q0"] * v)[:, None]))
    return fit_columns(design, t)


def published_positions(x, coef):
    return x["h0"] * (x["cw"] @ coef[:2]), x["q0"] * (x["cw"] @ coef[2:])


def coupled_fit(x, cost):
    t, u, v = cost.T
    prior = published_fit(x, cost)
    norm = float(np.mean(t * t)) + 1e-12

    def value(coef):
        h, q = coupled_positions(x, coef)
        e = t + h * u + q * v
        return np.mean(e**2) / norm + 0.001 * np.sum((coef - 1.0) ** 2)

    fit = minimize(
        value,
        prior,
        method="L-BFGS-B",
        bounds=[(0.25, 1.0)] * 4,
        options={"ftol": 1e-12, "maxiter": 150},
    )
    if not fit.success:
        raise RuntimeError(fit.message)
    return fit.x


def coupled_positions(x, coef):
    q = x["q0"] * (x["cw"] @ coef[2:])
    h = project((x["ds"] - q * x["dh"]) * (x["cw"] @ coef[:2]), x["h0"])
    return h, q


def rule_grid():
    rules = [
        dict(name="published", family="bartlett"),
        dict(name="coupled", family="bartlett"),
    ]
    for size, ridge, weight, family in product(
        (0.4, 1.2, 4.0), (0.03, 0.3), ("raw", "scaled"), ("bartlett", "conditional")
    ):
        rules.append(
            dict(
                name=f"{family}-{size}-{ridge}-{weight}",
                family=family,
                scale=size,
                ridge=ridge,
                weight=weight,
            )
        )
    for blend, scale, ridge in product((0.5, 0.9), (0.5, 1.5), (0.03, 0.3)):
        rules.append(
            dict(
                name=f"scenario-{blend}-{scale}-{ridge}",
                family="scenario",
                blend=blend,
                scale=scale,
                ridge=ridge,
                weight="scaled",
            )
        )
    for depth, rounds in product((2, 3), (6, 18, 36)):
        rules.append(
            dict(
                name=f"tree-{depth}-{rounds}",
                family="tree",
                depth=depth,
                rounds=rounds,
                learning_rate=0.20,
            )
        )
    return rules


def priors(x, rule):
    if rule["family"] == "scenario":
        mix = rule["blend"]
        c_h = 0.5 * (x["ch"] + x["edge_h"])
        c_t = 0.5 * (x["ct"] + x["edge_t"])
        sv = x["sim_var"]
        prior = np.maximum(x["non_delta"], 0.1) ** 2
        v = rule["scale"] ** 2 * (mix * sv + (1 - mix) * prior)
        cov = rule["scale"] ** 2 * (mix * x["sim_cross"] + (1 - mix) * x["qr"] * prior)
        mh = rule["scale"] * mix * x["sim_mh"]
        mt = rule["scale"] * mix * x["sim_mt"]
        q = np.clip(
            (cov + c_h * mt - c_t * mh - c_t * c_h)
            / np.maximum(v + 2 * c_h * mh + c_h**2, 1e-6),
            0.0,
            2.0,
        )
        return (
            q,
            (1 - mix) * x["ds"] + mix * x["sim_ds"],
            (1 - mix) * x["dh"] + mix * x["sim_dh"],
        )
    variance = (np.maximum(x["non_delta"], 0.1) * rule["scale"]) ** 2
    q = np.clip(
        (x["qr"] * variance - x["ct"] * x["ch"]) / (variance + x["ch"] ** 2), 0.0, 2.0
    )
    return q, x["ds"], x["dh"]


def blocks(x, rule):
    q, delta, hedge_delta = priors(x, rule)
    # Corrections to the non-delta risk hedge remain smaller where crossing the book is expensive.
    reliability = 0.25 + 0.75 / (
        1.0 + (x["ch"] / (np.maximum(x["non_delta"], 0.1) * rule["scale"])) ** 2
    )
    Q = x["qbasis"] * (x["qr"] * reliability)[:, None]
    if rule["family"] != "bartlett":
        H = np.column_stack(
            (
                x["dbasis"],
                (x["black_delta"] - x["ds"]) * 4,
                (x["classic_ds"] - x["ds"]) * 2,
                (x["black_hedge"] - x["dh"]) * q * 4,
                (x["classic_dh"] - x["dh"]) * q * 2,
            )
        )
    else:
        H = np.empty((len(q), 0))
    return q, Q, H, delta, hedge_delta


def linear_positions(x, block, coef):
    prior, Q, H, ds, dh = block
    nq = Q.shape[1]
    q = np.clip(prior + Q @ coef[:nq], 0.0, 2.0)
    raw = ds - q * dh + H @ coef[nq:]
    return project(raw, x["h0"]), q


def fit_rule(x, cost, rule):
    if rule["family"] == "tree":
        from .floor_tree import fit_tree

        return fit_tree(x, cost, rule)

    if rule["name"] == "published":
        return published_fit(x, cost)
    if rule["name"] == "coupled":
        return coupled_fit(x, cost)
    t, u, v = cost.T
    prior, Q, H, ds, dh = blocks(x, rule)
    nq = Q.shape[1]
    ncols = nq + H.shape[1]
    weights = (
        np.ones(len(t))
        if rule["weight"] == "raw"
        else 1.0 / np.maximum(x["sig_bp"], 25.0) ** 2
    )
    weights = weights / weights.sum()
    raw = ds - prior * dh
    det = (raw * np.sign(x["h0"]) > 0).astype(float)
    X = np.column_stack((Q * (v - det * dh * u)[:, None], H * (det * u)[:, None]))
    column = np.sqrt(np.maximum((X**2).T @ weights, 0.1))
    norm = max(float(weights @ (t**2)), 1e-12)

    # For clipped positions the exact objective is piecewise quadratic.
    def val(theta):
        c = theta / column
        rq = prior + Q @ c[:nq]
        q = np.clip(rq, 0.0, 2.0)
        rh = ds - q * dh + H @ c[nq:]
        h = project(rh, x["h0"])
        e = t + h * u + q * v
        live_h = (rh * np.sign(x["h0"]) > 0) & (abs(rh) < 3.0)
        # Permit a projected lower-bound coefficient to move into the feasible set at its kink.
        qactive = (rq >= 0) & (rq <= 2)
        w = weights * e
        grad = np.r_[
            Q.T @ (w * qactive * (v - live_h * u * dh)), H.T @ (w * live_h * u)
        ]
        loss = weights @ (e * e) + rule["ridge"] * (theta @ theta)
        return loss / norm, 2 * (grad / column + rule["ridge"] * theta) / norm

    fit = minimize(
        val,
        np.zeros(ncols),
        jac=True,
        method="L-BFGS-B",
        options={"ftol": 1e-10, "maxiter": 250, "maxls": 40},
    )
    if not np.isfinite(fit.fun) or fit.fun > val(np.zeros(ncols))[0] + 1e-8:
        raise RuntimeError("Conditional hedge optimization failed")
    return fit.x / column


def positions(x, rule, coefficients):
    if rule["family"] == "tree":
        from .floor_tree import tree_positions

        return tree_positions(x, rule, coefficients)

    coef = np.asarray(coefficients, dtype=float)
    if rule["name"] == "published":
        return published_positions(x, coef)
    if rule["name"] == "coupled":
        return coupled_positions(x, coef)
    return linear_positions(x, blocks(x, rule), coef)


def net(c, h, q):
    return c[:, 0] + h * c[:, 1] + q * c[:, 2]
