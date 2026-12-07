"""Descriptive overall mean on the union of disjoint scored opening cohorts."""

import numpy as np
from .durable_eval import score
from .floor_eval import compare, BLOCKS, METHODS


def pooled(daily_sets):
    dates = np.concatenate([d["date"] for d in daily_sets])
    # An opening date has one next exchange session; the supplemental dates were never in the main ledger.
    if len(dates) != len(np.unique(dates)):
        raise ValueError("Pooled cohorts have overlapping opening dates")
    order = np.argsort(dates)
    return {
        key: np.concatenate([d[key] for d in daily_sets])[order]
        for key in daily_sets[0]
    }


def pooled_result(daily):
    result = {}
    for ref in METHODS[1:]:
        conventional = compare(daily, ref, BLOCKS)
        alt = score(
            daily["date"],
            np.sqrt(daily["ss_model"] / daily["n"]),
            np.sqrt(daily["ss_" + ref] / daily["n"]),
            blocks=(5,),
            margin_pct=4.0,
        )
        conventional["equal_session_gain_pct"] = alt["gain_pct"]
        conventional["equal_session_ic95"] = alt["ic95"]["5"]
        result[ref] = conventional
    return result


def precision_check(daily, draws=100000, seed=73091):
    """Independent implementation summing whole circular blocks, preserving the last partial block."""
    block = 5
    n = len(daily["n"])
    if n <= block:
        return {}
    cols = ["ss_model", "ss_bartlett_051", "ss_bartlett_flexible"]
    a = np.stack([daily[k] for k in cols], axis=1)

    def sums(length):
        extended = np.concatenate((a, a[:length]))
        c = np.vstack((np.zeros((1, 3)), np.cumsum(extended, axis=0)))
        return c[length : length + n] - c[:n]

    full = sums(block)
    partial = sums(n % block) if n % block else None
    chunks = (n + block - 1) // block
    rng = np.random.default_rng(seed)
    baseline = a.sum(axis=0)
    observed = 0.96**2 * baseline[1:] - baseline[0]
    gains = []
    extreme = np.zeros(2, int)
    for offset in range(0, draws, 160):
        ids = rng.integers(n, size=(min(160, draws - offset), chunks))
        total = (
            full[ids].sum(axis=1)
            if partial is None
            else full[ids[:, :-1]].sum(axis=1) + partial[ids[:, -1]]
        )
        gains.append(100 * (1 - np.sqrt(total[:, 0, None] / total[:, 1:])))
        boot = 0.96**2 * total[:, 1:] - total[:, 0, None]
        extreme += np.sum(boot - observed >= observed, axis=0)
    g = np.vstack(gains)
    prob = (extreme + 1) / (draws + 1)
    return {
        ref: dict(
            draws=draws,
            block=block,
            ic95=np.quantile(g[:, j], [0.025, 0.975]).tolist(),
            p_margin4=float(prob[j]),
            mc_se_p=float(np.sqrt(prob[j] * (1 - prob[j]) / draws)),
        )
        for j, ref in enumerate(METHODS[1:])
    }
