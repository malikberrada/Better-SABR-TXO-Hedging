"""Quote every maturity on a common supported price grid before enforcing calendar order."""

import numpy as np

from .benchmark import black, hagan
from .overlay import CallBook, convex_curve


def strike_arrays(day, pars):
    kn = day.k / day.f
    high = 2 * max(1.0, kn.max())
    grid = np.unique(np.r_[0.0, kn, high])
    out = []
    for series, par in sorted(
        pars.items(), key=lambda item: int(day.t[day.series == item[0]][0])
    ):
        mask = day.series == series
        f = float(day.f[mask][0])
        dt = int(day.t[mask][0])
        t = dt / 365.0
        # The anchors are used only as numerical boundary conditions. All other
        # strikes use the same fitted smile, including on a shorter sparse expiry.
        xx = grid[1:-1]
        vol = hagan(f, f * xx, t, par[0], 0.5, par[1], par[2])
        side = np.where(xx >= 1, 1.0, -1.0)
        otm = black(1.0, xx, t, vol, side)
        prior = np.r_[1.0, otm + np.maximum(1.0 - xx, 0.0), 0.0]
        train = mask & ~day.held
        xs = kn[train]
        sort = np.argsort(xs)
        xs = xs[sort]
        observed = (day.p[train] / day.f[train] + np.maximum(1.0 - kn[train], 0.0))[
            sort
        ]
        residual = observed - prior[np.searchsorted(grid, xs)]
        out.append((dt, prior, xs, residual))
    return grid, out


def correction(grid, xs, residual, width):
    g = grid[1:-1]
    if width <= 2:
        shift = np.interp(g, xs, residual)
    else:
        # Batched, centered weighted least squares with a constant fallback.
        n = min(width, len(xs))
        idx = np.argsort(np.abs(xs[None, :] - g[:, None]), axis=1, kind="stable")[:, :n]
        dx = xs[idx] - g[:, None]
        radius = np.maximum(np.max(abs(dx), axis=1, keepdims=True), 1e-7) * 1.1
        u = dx / radius
        w = (1.0 - np.abs(u) ** 3) ** 3
        sw = w.sum(axis=1)
        xu = (w * u).sum(axis=1) / sw
        y = residual[idx]
        yu = (w * y).sum(axis=1) / sw
        cov = (w * (u - xu[:, None]) * (y - yu[:, None])).sum(axis=1)
        var = (w * (u - xu[:, None]) ** 2).sum(axis=1)
        slope = np.divide(cov, var, out=np.zeros_like(cov), where=var > 1e-12)
        shift = yu - xu * slope
    outside = np.maximum(xs[0] - g, np.maximum(g - xs[-1], 0.0))
    gap = max(2.0 * np.median(np.diff(xs)), 1e-6)
    return np.r_[0.0, shift * np.exp(-outside / gap), 0.0]


def reliability(grid, xs):
    # A smile observed on just one side gives little information on its opposite wing.
    outside = np.maximum(xs[0] - grid, np.maximum(grid - xs[-1], 0.0))
    distance = max(1.5 * np.median(np.diff(xs)), 1e-6)
    return np.maximum(0.0005, np.exp(-outside / distance))


def assemble(grid, base, weight, method):
    labels = [t for t, _, _, _ in base]
    initial = np.stack(
        [convex_curve(grid, prior + weight * shift) for _, prior, shift, _ in base]
    )
    if method == "up":
        result = np.maximum.accumulate(initial, axis=0)
    elif method == "down":
        result = initial.copy()
        for j in range(len(result) - 2, -1, -1):
            result[j] = convex_curve(grid, np.minimum(result[j], result[j + 1]))
    elif method == "isotonic":
        # Weighted isotonic regression by strike. For increasing fits the solution
        # at i is max over l <= i of min over u >= i of weighted means on [l,u].
        # Vectorization across strikes is cheap for a handful of expiries.
        weights = np.stack([v for _, _, _, v in base])

        def sums(values):
            return np.vstack([np.zeros(len(grid)), np.cumsum(values, axis=0)])

        sw = sums(weights)
        sp = sums(weights * initial)
        isotonic = np.empty_like(initial)
        for i in range(len(initial)):
            low = []
            for left in range(i + 1):
                low.append(
                    np.min((sp[i + 1 :] - sp[left]) / (sw[i + 1 :] - sw[left]), axis=0)
                )
            isotonic[i] = np.max(low, axis=0)
        result = np.stack([convex_curve(grid, row) for row in isotonic])
    else:
        raise ValueError("Unknown calendar fit")
    return CallBook(grid, dict(zip(labels, result)))


def wing_book(day, pars, width, weight, method):
    grid, parts = strike_arrays(day, pars)
    base = [
        (t, prior, correction(grid, xs, y, width), reliability(grid, xs))
        for t, prior, xs, y in parts
    ]
    return assemble(grid, base, weight, method)


def choose_wing(days, progress):
    widths = (2, 5)
    weights = (0.35, 0.65, 1.0)
    methods = ("up", "down", "isotonic")
    scores = {(width, w, m): 0.0 for width in widths for w in weights for m in methods}
    total = 0
    with progress.stage(
        "Prix TXO | estimation des ailes sur tout le développement", len(days)
    ) as up:
        for i, (d, _, pars, _) in enumerate(days):
            mask = d.held
            grid, parts = strike_arrays(d, pars)
            for width in widths:
                base = [
                    (t, p, correction(grid, x, y, width), reliability(grid, x))
                    for t, p, x, y in parts
                ]
                for w in weights:
                    for method in methods:
                        b = assemble(grid, base, w, method)
                        e = (
                            (
                                b.quote(d.f[mask], d.k[mask], d.t[mask], d.c[mask])
                                - d.p[mask]
                            )
                            / d.f[mask]
                            * 1e4
                        )
                        scores[width, w, method] += e @ e
            total += int(mask.sum())
            up(i + 1, d.date)
    grid = [
        dict(width=k[0], weight=k[1], method=k[2], rmse_bp=float(np.sqrt(v / total)))
        for k, v in scores.items()
    ]
    best = min(grid, key=lambda r: r["rmse_bp"])
    return {**best, "contracts": total, "selection": grid}


def closing_book(day, pars, wing):
    """Fit a convex mixture of coherent calendar surfaces to today's other strikes."""
    grid, parts = strike_arrays(day, pars)
    base = [
        (t, p, correction(grid, x, y, wing["width"]), reliability(grid, x))
        for t, p, x, y in parts
    ]
    labels = [r[0] for r in base]
    raw = np.stack(
        [convex_curve(grid, p + wing["weight"] * adj) for _, p, adj, _ in base]
    )
    surfaces = []
    if len(base) == 1:
        return CallBook(grid, {labels[0]: raw[0]})
    # An anchor uses that maturity's fitted smile without imposing one direction
    # of adjustment on every other maturity. The two sweeps enforce calendar order.
    for anchor in range(len(base)):
        adjusted = raw.copy()
        for j in range(anchor - 1, -1, -1):
            adjusted[j] = convex_curve(grid, np.minimum(adjusted[j], adjusted[j + 1]))
        for j in range(anchor + 1, len(base)):
            adjusted[j] = np.maximum(adjusted[j], adjusted[j - 1])
        surfaces.append(adjusted)
    pooled = assemble(grid, base, wing["weight"], "isotonic")
    surfaces.append(np.stack([pooled.calls[t] for t in labels]))
    # A maturity with inconsistent closing marks can distort the others. Build
    # one alternative per maturity by interpolating its normalized calls in time.
    # All remaining maturities retain convexity, parity and calendar order.
    for hole in range(len(base)):
        ex = base[:hole] + base[hole + 1 :]
        cropped = assemble(grid, ex, wing["weight"], "isotonic").calls
        lo = labels[hole - 1] if hole > 0 else 0
        lower = cropped[lo] if lo else np.maximum(1.0 - grid, 0.0)
        if hole == len(base) - 1:
            value = np.maximum(lower, raw[hole])
        else:
            hi = labels[hole + 1]
            mix = (labels[hole] - lo) / (hi - lo)
            value = (1.0 - mix) * lower + mix * cropped[hi]
        surfaces.append(
            np.stack([value if j == hole else cropped[t] for j, t in enumerate(labels)])
        )
    cube = np.stack(surfaces)
    in_sample = ~day.held
    ti = np.searchsorted(labels, day.t[in_sample])
    xi = np.searchsorted(grid, day.k[in_sample] / day.f[in_sample])
    observed = day.p[in_sample] / day.f[in_sample] + np.maximum(
        1.0 - day.k[in_sample] / day.f[in_sample], 0.0
    )
    residual = (cube[:, ti, xi] - observed) * 1e4
    gram = (residual @ residual.T) / np.count_nonzero(in_sample)
    w = np.zeros(len(cube))
    w[np.argmin(gram.diagonal())] = 1.0
    for _ in range(40):
        grad = gram @ w
        vertex = int(np.argmin(grad))
        gap = w @ grad - grad[vertex]
        curvature = w @ grad + gram[vertex, vertex] - 2.0 * grad[vertex]
        if gap < 1e-12 or curvature <= 0.0:
            break
        a = min(1.0, gap / curvature)
        w *= 1.0 - a
        w[vertex] += a
    # A single set of nonnegative weights across the entire surface preserves
    # all the inequalities satisfied by each candidate.
    averaged = np.tensordot(w, cube, axes=1)
    return CallBook(grid, dict(zip(labels, averaged)))
