"""Forward validation and single-future conditional squared-error projections."""

from itertools import product
import hashlib
import numpy as np
from scipy.spatial import cKDTree
from sklearn.ensemble import HistGradientBoostingRegressor
from .durable_features import ANCHORS

RIDGES = ("replay", "smile", "all", "flow")
DECAYS = ("pooled", "recent")
ANCHOR_SET = [*ANCHORS, "intraday_range", "intraday_return", "intraday_pooled"]
RULES = ANCHOR_SET + [
    f"linear-{group}-{pen}-{decay}"
    for group, pen, decay in product(RIDGES, ("0.08", "0.4", "2"), DECAYS)
]
RULES += [
    f"tree-{anchor}-{leaves}"
    for anchor, leaves in product(("bartlett", "surface_mirror"), (7, 17))
]
RULES += [
    f"local-{n}-{a}" for n, a in product((80, 240, 700), ("bartlett", "surface_mirror"))
]
NODE = {"bartlett": 0, "surface_mirror": 6}


def rows(frames, held):
    kept = []
    for f in frames:
        mask = (f.held if held else ~f.held) & np.isfinite(f.y + f.move)
        if mask.any():
            q = f.quotes
            kept.append(
                dict(
                    date=np.full(mask.sum(), f.date),
                    y=f.y[mask],
                    move=f.move[mask],
                    fee=f.fee[mask],
                    side=f.side[mask],
                    a=q.anchors[mask],
                    x=q.linear[mask],
                    tree=q.tree[mask],
                )
            )
    if not kept:
        return None
    return {k: np.concatenate([r[k] for r in kept]) for k in kept[0]}


def take(batch, mask):
    return {k: v[mask] for k, v in batch.items()}


def cols(group, dim):
    if group == "replay":
        return np.arange(11)
    if group == "flow":
        return np.r_[np.arange(17), np.arange(dim - 14, dim)]
    if group == "smile":
        return np.r_[np.arange(17), np.arange(44, min(51, dim))]
    return np.arange(dim)


def loc(x):
    # Anchors occupy columns 0:7. Log-moneyness is expressed in option standard deviations.
    return np.column_stack(
        [
            np.clip(x[:, 7], -5, 5),
            x[:, 8] * 0.8,
            np.log(x[:, 9]) * 0.65,
            np.clip(x[:, 11], -4, 4) * 0.25,
            np.clip(x[:, 12], -1, 2) * 0.35,
            x[:, 16] * 0.60,
            np.clip(x[:, 14], -3, 3) * 0.25,
            np.clip(x[:, 19], -1, 1) * 0.20,
        ]
    )


def bounded(raw, side):
    return np.clip(
        raw, -(side == -1).astype(float) - 0.12, (side == 1).astype(float) + 0.12
    )


def err(batch, h):
    return batch["y"] - batch["move"] * h - batch["fee"] * abs(h)


def param_fingerprint(batch):
    sha = hashlib.sha256()
    for key in ("date", "side", "y", "move", "fee", "a", "x", "tree"):
        val = batch[key]
        if val.dtype.kind == "U":
            raw = "|".join(val).encode()
        else:
            raw = np.asarray(np.round(val, 9), dtype="<f8").tobytes()
        sha.update(key.encode() + b"\0" + raw)
    return sha.hexdigest()


class ConditionalHedge:
    def __init__(self, train, names):
        self.names = list(names)
        self.ridge = {}
        self.trees = {}
        self.neighbors = None
        self.design_dim = train["x"].shape[1]
        x = train["x"]
        d = train["move"] + train["side"] * train["fee"]
        dd = d * d
        target = train["y"] - train["a"][:, 1] * d
        unique, idx, n = np.unique(
            train["date"], return_inverse=True, return_counts=True
        )
        smooth = (0.5 ** ((len(unique) - 1 - idx) / 252.0)) / (
            1.0 + np.abs(train["move"]) / 180
        )
        # Scale the growing normal equations in units of one average observation.
        for decay, w in [("pooled", np.ones(len(d))), ("recent", smooth / n[idx])]:
            specs = [s for s in names if s.startswith("linear-") and s.endswith(decay)]
            if not specs:
                continue
            w = w / w.sum()
            gram = x.T @ ((dd * w)[:, None] * x)
            rhs = x.T @ (w * d * target)
            for key in specs:
                _, group, pen, _ = key.split("-")
                use = cols(group, self.design_dim)
                mat = gram[np.ix_(use, use)].copy()
                ii = np.diag_indices(len(use))
                mat[ii] += float(pen) * np.maximum(np.diag(mat), 40.0)
                self.ridge[key] = (use, np.linalg.solve(mat, rhs[use]))
        for key in names:
            if not key.startswith("tree-"):
                continue
            _, anchor, leaf = key.split("-")
            prior = train["a"][:, NODE[anchor]]
            pseudo = np.divide(
                train["y"] - prior * d, d, out=np.zeros(len(d)), where=abs(d) > 1e-7
            )
            weights = dd / (1.0 + abs(train["move"]) / 320)
            weights /= max(weights.mean(), 1e-12)
            est = HistGradientBoostingRegressor(
                max_iter=85,
                max_leaf_nodes=int(leaf),
                learning_rate=0.055,
                min_samples_leaf=35,
                l2_regularization=4,
                early_stopping=False,
                random_state=1115,
            )
            est.fit(train["tree"], np.clip(pseudo, -2, 2), sample_weight=weights)
            self.trees[key] = est
        if any(s.startswith("local-") for s in names):
            self.neighbors = cKDTree(loc(train["tree"]))
            self.loc_move = d
            self.loc_y = train["y"]
            self.loc_a = train["a"]
            self.loc_n = len(d)
            self.loc_w = 1.0 / (1.0 + abs(train["move"]) / 230.0)

    def predict(self, quotes, side):
        a, x, tree = quotes
        result = {}
        for key in self.names:
            if key in ANCHOR_SET:
                result[key] = a[:, ANCHOR_SET.index(key)]
            elif key.startswith("linear-"):
                use, coef = self.ridge[key]
                result[key] = bounded(a[:, 1] + x[:, use] @ coef, side)
            elif key.startswith("tree-"):
                anchor = key.split("-")[1]
                result[key] = bounded(
                    a[:, NODE[anchor]] + self.trees[key].predict(tree), side
                )
        local = [key for key in self.names if key.startswith("local-")]
        if local:
            coord = loc(tree)
            largest = min(self.loc_n, max(int(s.split("-")[1]) for s in local))
            values = {k: [] for k in local}
            for i in range(0, len(side), 512):
                dist, ind = self.neighbors.query(
                    coord[i : i + 512], k=largest, workers=1
                )
                if largest == 1:
                    dist, ind = dist[:, None], ind[:, None]
                for key in local:
                    _, ns, anchor = key.split("-")
                    n = int(ns)
                    ids = ind[:, :n]
                    df = self.loc_move[ids]
                    ds = dist[:, :n]
                    val = self.loc_y[ids] - df * self.loc_a[ids, NODE[anchor]]
                    w = self.loc_w[ids] / (0.12 + ds * ds)
                    den = (w * df * df).sum(axis=1)
                    shrink = 0.15 * np.maximum(den, 1000.0 * w.sum(axis=1))
                    correction = (w * df * val).sum(axis=1) / np.maximum(
                        den + shrink, 1e-9
                    )
                    values[key].append(a[i : i + len(ids), NODE[anchor]] + correction)
            for key in local:
                result[key] = bounded(np.concatenate(values[key]), side)
        return np.column_stack([result[k] for k in self.names])


def prediction(est, batch):
    return est.predict([batch[k] for k in ("a", "x", "tree")], batch["side"])


def folds(era):
    if era == "early":
        return [
            ("20020701", "20021231"),
            ("20030101", "20030630"),
            ("20030701", "20031231"),
        ]
    return [(f"{y}0101", f"{y}1231") for y in range(2009, 2019)]


def pick_mixture(batch, all_preds, option_qty=None, reference=None):
    dates, idx = np.unique(batch["date"], return_inverse=True)

    def error(h, oq):
        e = err(batch, h)
        if oq is not None:
            e = e - oq * (batch["option_mid"] + batch["spread"] + batch["option_fee"])
        return e

    ref = (
        err(batch, batch["a"][:, 0]) ** 2
        if reference is None
        else error(*reference) ** 2
    )
    bs = np.bincount(idx, weights=ref)
    rng = np.random.default_rng(51051)
    N = len(dates)
    length = min(N, 5)
    samples = rng.integers(N, size=(256, (N + length - 1) // length))
    draws = ((samples[:, :, None] + np.arange(length)) % N).reshape(256, -1)[:, :N]
    counts = np.zeros((len(draws), N))
    np.add.at(counts, (np.arange(len(draws))[:, None], draws), 1)
    base_boot = counts @ bs
    periods = np.array(
        [x[:4] if N > 350 else x[:4] + str(int(x[4:6]) > 6) for x in dates]
    )
    yr = [periods == p for p in np.unique(periods)]

    def score(h, oq=None):
        ss = np.bincount(idx, weights=error(h, oq) ** 2)
        annual = np.array([np.sqrt(ss[m].sum() / bs[m].sum()) for m in yr])
        tail = np.quantile(np.sqrt((counts @ ss) / np.maximum(base_boot, 1e-18)), 0.90)
        return float(
            0.30 * np.sqrt(ss.sum() / bs.sum())
            + 0.30 * annual.mean()
            + 0.20 * np.quantile(annual, 0.85)
            + 0.20 * tail
        )

    scores = [
        score(h, None if option_qty is None else option_qty[:, j])
        for j, h in enumerate(all_preds.T)
    ]
    j = int(np.argmin(scores))
    w = np.zeros(len(scores))
    w[j] = 1.0
    best = scores[j]
    for _ in range(2):
        refh = all_preds @ w
        refq = None if option_qty is None else option_qty @ w
        winner = (best, None, None)
        for j in range(len(w)):
            for u in (0.2, 0.4, 0.6, 0.8):
                sc = score(
                    (1 - u) * refh + u * all_preds[:, j],
                    None if refq is None else (1 - u) * refq + u * option_qty[:, j],
                )
                if sc < winner[0] - 1e-10:
                    winner = (sc, j, u)
        if winner[1] is None:
            break
        best, j, u = winner
        w *= 1 - u
        w[j] += u
    return w, best, scores


def select_model(frames, era, progress):
    tr = rows(frames, False)
    held = rows(frames, True)
    splits = folds(era)
    out = []
    ms = []
    with progress.stage(
        "Couverture | validations chronologiques des ratios", len(splits)
    ) as up:
        for i, (a, b) in enumerate(splits, 1):
            mask = (held["date"] >= a) & (
                held["date"] < b
            )  # opens strictly before the terminal day
            # Only one-calendar-day outcomes strictly matured before the first validation opening.
            prev = (
                (
                    np.datetime64(a[:4] + "-" + a[4:6] + "-" + a[6:])
                    - np.timedelta64(1, "D")
                )
                .astype(str)
                .replace("-", "")
            )
            train = take(tr, tr["date"] < prev)
            if not mask.any() or len(train["date"]) < 32:
                up(i, "aucune période admissible")
                continue
            va = take(held, mask)
            est = ConditionalHedge(train, RULES)
            out.append(prediction(est, va))
            ms.append(va)
            up(i, a)
    if not out:
        raise ValueError("No eligible chronological training folds")
    v = {k: np.concatenate([b[k] for b in ms]) for k in ms[0]}
    full = np.concatenate(out)
    with progress.stage(
        "Couverture | choix de la combinaison avant la réserve", 1
    ) as up:
        w, score, scores = pick_mixture(v, full)
        up(1, era)
    names = [n for n, u in zip(RULES, w) if u > 0]
    weights = w[w > 0]
    final = ConditionalHedge(tr, names)
    return dict(
        era=era,
        names=names,
        weights=weights.tolist(),
        training_intervals=len(tr["date"]),
        fit_first=str(tr["date"][0]),
        fit_last=str(tr["date"][-1]),
        last_training_date=str(frames[-1].date),
        input_sha256=param_fingerprint(tr),
        selection_score=score,
        validation_n=len(v["date"]),
        candidates={s: float(k) for s, k in zip(RULES, scores)},
    ), final


def frozen_fit(frames, rule):
    tr = rows(frames, False)
    if param_fingerprint(tr) != rule["input_sha256"]:
        from .durable_integrity import check_development

        check_development(tr, rule["era"], "single")
    return ConditionalHedge(tr, rule["names"])
