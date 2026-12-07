"""Small risk trees with joint least-squares changes to the TX and TXO quantities."""

import numpy as np
from sklearn.tree import DecisionTreeRegressor

from .floor_model import fit_rule, positions, project, net

BASE_RULE = dict(
    name="conditional-4.0-0.3-scaled",
    family="conditional",
    scale=4.0,
    ridge=0.3,
    weight="scaled",
)


def features(x):
    return np.column_stack(
        (
            x["zt"],
            x["zh"],
            x["sm"],
            x["s"],
            x["h0"],
            x["qr"],
            x["logt"],
            x["lp"],
            x["ct_w"],
            x["ch_w"],
            x["sim_ds"] - x["ds"],
            x["sim_dh"] - x["dh"],
            x["sim_cross"] / np.maximum(x["sim_var"], 1.0),
            x["edge_t"] / np.maximum(x["non_delta"], 1.0),
            x["edge_h"] / np.maximum(x["non_delta"], 1.0),
        )
    )


def leaf_ids(x, tree):
    ids = np.zeros(len(x), dtype=int)
    left, right, field, cut = (
        np.asarray(tree[k]) for k in ("left", "right", "field", "cut")
    )
    for _ in range(tree["depth"]):
        active = left[ids] >= 0
        cur = ids[active]
        ids[active] = np.where(x[active, field[cur]] <= cut[cur], left[cur], right[cur])
    return ids


def step_positions(x, h, q, updates, rate):
    q1 = np.clip(q + rate * x["qr"] * updates[:, 1], 0.0, 2.0)
    h1 = project(
        h + rate * x["gt"] * x["s"] * updates[:, 0] - (q1 - q) * x["dh"], x["h0"]
    )
    return h1, q1


def fit_tree(x, cost, rule):
    coef = fit_rule(x, cost, BASE_RULE)
    h, q = positions(x, BASE_RULE, coef)
    F = features(x).astype(np.float32)
    t, u, v = cost.T
    w = 1 / np.maximum(x["sig_bp"], 25.0) ** 2
    w /= w.mean()
    X = np.column_stack((u * x["s"] * x["gt"], x["qr"] * (v - u * x["dh"])))
    size = (X**2).sum(axis=1) + np.median((X * X).sum(axis=1)) * 0.15 + 1e-6
    prior = np.maximum(np.diag(X.T @ (w[:, None] * X)) / len(w), 1.0)
    specs = []
    for k in range(rule["rounds"]):
        e = net(cost, h, q)
        pseudo = np.clip(-e[:, None] * X / size[:, None], -2.0, 2.0)
        fitted = DecisionTreeRegressor(
            max_depth=rule["depth"], min_samples_leaf=120, random_state=6273 + k
        )
        fitted.fit(F, pseudo, sample_weight=w * size)
        tr = fitted.tree_
        tree = dict(
            depth=int(tr.max_depth),
            left=tr.children_left.tolist(),
            right=tr.children_right.tolist(),
            field=tr.feature.tolist(),
            cut=tr.threshold.tolist(),
        )
        leaf = leaf_ids(F, tree)
        np.testing.assert_array_equal(leaf, fitted.apply(F))
        update = np.zeros((len(tree["left"]), 2))
        for node in np.unique(leaf):
            m = leaf == node
            a = X[m]
            wg = w[m]
            gram = a.T @ (wg[:, None] * a)
            gram += np.diag(0.25 * np.maximum(np.diag(gram), 40 * prior))
            update[node] = np.clip(
                np.linalg.solve(gram + np.eye(2) * 1e-8, -a.T @ (wg * e[m])), -0.7, 0.7
            )
        tree["values"] = update.tolist()
        specs.append(tree)
        h, q = step_positions(x, h, q, update[leaf], rule["learning_rate"])
    return dict(base=coef.tolist(), trees=specs)


def tree_positions(x, rule, coef):
    h, q = positions(x, BASE_RULE, coef["base"])
    F = features(x).astype(np.float32)
    for tree in coef["trees"]:
        inc = np.asarray(tree["values"])[leaf_ids(F, tree)]
        h, q = step_positions(x, h, q, inc, rule["learning_rate"])
    return h, q
