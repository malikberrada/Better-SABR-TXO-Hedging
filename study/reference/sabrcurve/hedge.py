"""Regularized conditional hedge with a single TX future, fitted on past P&L."""

import numpy as np

from .overlay import state_features

COLUMNS = (
    (0, 1, 2),
    (0, 1, 2, 3, 4, 5),
    (0, 1, 2, 3, 6, 8),
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10),
)
PRIORS = (0.0, 0.5, 1.0)
POWERS = (0, 1)
FEES = 0.5


def design(d, price, native, baseline, history, slopes=None):
    delta, x = state_features(d, price, history, native[1], slopes)
    # Covariance hedge under physical returns is shrunk to a blend of two structural deltas.
    h = 0.85 * delta + 0.15 * native[2]
    return h, x, baseline[:, 2] - h


def stats(d, features):
    h, x, b = features
    tr = (~d.held) & np.isfinite(d.change + d.future_move)
    if not tr.any():
        return None
    dx = d.future_move / d.f[tr] * 1e4
    y = d.change[tr] / d.f[tr] * 1e4
    f = FEES * d.front / d.f[tr]
    # In the documented call/put bounds, abs(hedge) == side * hedge exactly.
    dx = dx + d.c[tr] * f
    a = np.column_stack([x[tr] * dx[:, None], b[tr] * dx, y - h[tr] * dx])
    covariance = (a.T @ a) / len(a)
    strength = float(abs(d.future_move / d.f[tr] * 1e4).mean() / 150 + 1.0)
    return np.array([covariance, covariance / strength])


def coefficients(average, rule):
    m = average[rule["power"]]
    cols = rule["columns"]
    gram = m[np.ix_(cols, cols)]
    g = m[cols, -1] - rule["prior"] * m[cols, -2]
    return np.linalg.solve(gram + np.eye(len(cols)) * rule["ridge"] * 1e4, g)


def hedge(side, features, rule, coef):
    h, x, b = features
    return np.clip(
        h + rule["prior"] * b + x[:, rule["columns"]] @ coef,
        -(side == -1).astype(float),
        (side == 1).astype(float),
    )
