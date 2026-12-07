"""Static one-day conditional risk regression with two tradable hedge instruments."""

from itertools import product
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from .durable_fit import folds, take, pick_mixture

BASE = [
    f"b-{risk}-{w}-{cost}"
    for risk, w, cost in product(
        ("vega", "gamma"), ("0", "0.25", "0.5", "0.75", "1", "1.25"), ("0", "2")
    )
    if w != "0" or (risk == "vega" and cost == "0")
]
PHYSICAL = [
    f"s-{anchor}-{col}-{scale}"
    for anchor, col, scale in product((0, 5, 8), (0, 2, 3), (0.6, 1.0))
]
LINEAR = [
    f"l-{a}-{q}-{ridge}" for a, q, ridge in product((0, 5, 8), (0, 2), (0.1, 0.75, 3.0))
]
TREES = [f"t-{a}-{prior}" for a, prior in product((0, 5), (0, 2))]
NAMES = BASE + PHYSICAL + LINEAR + TREES


def holdings(H, Q, extra=0.0):
    Q = np.clip(Q, 0, 2.0)
    return np.clip(H[:, 0] - Q * H[:, 1] + extra, -3.0, 3.0), Q


def pnl(data, h, q, cost=1.0):
    return (
        data["y"]
        - h * data["move"]
        - q * data["option_mid"]
        - cost * (abs(h) * data["fee"] + q * (data["spread"] + data["option_fee"]))
    )


def template(a, idx):
    return np.column_stack((a["ca"][:, idx], a["ch"][:, idx]))


class PairHedge:
    def __init__(self, train, names):
        self.names = list(names)
        self.models = {}
        for key in names:
            typ, *args = key.split("-")
            if typ not in ("l", "t"):
                continue
            a, prior = map(int, args[:2])
            H = template(train, a)
            q0 = train["av"][:, prior]
            av = train["av"]
            fb = train["fb"]
            opt = train["option_mid"] + train["spread"] + train["option_fee"]
            sign = np.sign(H[:, 0] - q0 * H[:, 1])
            dx = train["move"] + sign * train["fee"]
            residual = opt - H[:, 1] * dx
            # Learn an option ratio conditional on the part not explained by the future.
            y = train["y"] - H[:, 0] * dx - q0 * residual
            if typ == "t":
                w = residual**2 / (1 + abs(residual) / 180.0)
                w = w / max(w.mean(), 1e-12)
                target = np.divide(
                    y, residual, out=np.zeros_like(y), where=abs(residual) > 1e-8
                )
                tree = HistGradientBoostingRegressor(
                    max_iter=75,
                    max_leaf_nodes=9,
                    learning_rate=0.055,
                    min_samples_leaf=30,
                    l2_regularization=4.0,
                    early_stopping=False,
                    random_state=1214,
                )
                tree.fit(train["tree"], np.clip(target, -2, 2), sample_weight=w)
                self.models[key] = tree
            else:
                ridge = float(args[2])
                X = np.column_stack((dx[:, None] * fb, residual[:, None] * av))
                wg = 1.0 / (1.0 + abs(train["move"]) / 430.0) / len(y)
                gram = X.T @ (wg[:, None] * X)
                ii = np.diag_indices(len(gram))
                gram[ii] += ridge * np.maximum(np.diag(gram), 3.0)
                self.models[key] = np.linalg.solve(gram, X.T @ (wg * y))

    def predict(self, values):
        hs = []
        qs = []
        for key in self.names:
            typ, *args = key.split("-")
            if typ == "b":
                risk, w, cost = args
                col = 0 if risk == "vega" else 1
                H = template(values, 0)
                q = values["av"][:, col] * float(w) / (1 + float(cost) * values["cost"])
                h, q = holdings(H, q)
            elif typ == "s":
                a, col = int(args[0]), int(args[1])
                H = template(values, a)
                h, q = holdings(H, values["av"][:, col] * float(args[2]))
            else:
                a, prior = map(int, args[:2])
                H = template(values, a)
                q0 = values["av"][:, prior]
                if typ == "l":
                    coeff = self.models[key]
                    dim = values["fb"].shape[1]
                    h, q = holdings(
                        H, q0 + values["av"] @ coeff[dim:], values["fb"] @ coeff[:dim]
                    )
                else:
                    h, q = holdings(H, q0 + self.models[key].predict(values["tree"]))
            hs.append(h)
            qs.append(q)
        return np.column_stack(hs), np.column_stack(qs)


def select_pair(data, era, progress):
    trains = ~data["held"]
    splits = folds(era)
    obs = []
    hh = []
    qq = []
    with progress.stage(
        "Deux instruments | validation des quantités et du contrôle Bartlett",
        len(splits),
    ) as up:
        for i, (a, b) in enumerate(splits, 1):
            prev = (
                (
                    np.datetime64(a[:4] + "-" + a[4:6] + "-" + a[6:])
                    - np.timedelta64(1, "D")
                )
                .astype(str)
                .replace("-", "")
            )
            tr = trains & (data["date"] < prev)
            va = data["held"] & (data["date"] >= a) & (data["date"] < b)
            if tr.sum() < 32 or not va.any():
                up(i, "période sans observations")
                continue
            v = take(data, va)
            est = PairHedge(take(data, tr), NAMES)
            h, q = est.predict(v)
            obs.append(v)
            hh.append(h)
            qq.append(q)
            up(i, a)
    if not obs:
        raise ValueError("Too few paired development observations")
    v = {k: np.concatenate([a[k] for a in obs]) for k in obs[0]}
    h = np.concatenate(hh)
    q = np.concatenate(qq)
    j = NAMES.index("b-vega-1-0")
    with progress.stage(
        "Deux instruments | sélection avant ouverture des réserves", 1
    ) as up:
        weights, score, scores = pick_mixture(v, h, q, (h[:, j], q[:, j]))
        up(1, era)
    names = [x for x, y in zip(NAMES, weights) if y > 0]
    bench = BASE[int(np.argmin(scores[: len(BASE)]))]
    rule = dict(
        era=era,
        names=names,
        weights=weights[weights > 0].tolist(),
        benchmark=bench,
        training_n=int(trains.sum()),
        training_first=str(data["date"][trains][0]),
        training_last=str(data["date"][trains][-1]),
        validation_n=len(v["date"]),
        objective=score,
        cv_candidates=dict(zip(NAMES, scores)),
    )
    selected = PairHedge(
        take(data, trains),
        list(dict.fromkeys([*names, bench, "b-vega-1-0", "b-gamma-1-0"])),
    )
    return rule, selected


def policy(est, rule, values):
    h, q = est.predict(values)

    def md(name):
        j = est.names.index(name)
        return h[:, j], q[:, j]

    idx = [est.names.index(n) for n in rule["names"]]
    w = np.array(rule["weights"])
    return {
        "model": (h[:, idx] @ w, q[:, idx] @ w),
        "bartlett_pair": md(rule["benchmark"]),
        "bartlett_vega": md("b-vega-1-0"),
        "bartlett_gamma": md("b-gamma-1-0"),
        "bartlett_single": (values["ca"][:, 0], np.zeros(len(h))),
    }
