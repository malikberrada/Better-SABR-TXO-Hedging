import numpy as np
from . import Engine, Shape, Mixture, calendar_calls
from .benchmark import black, iv, hagan
from .dataio import load
from .progress import Progress


def check(backend="auto", progress=None):
    prog = progress or Progress()
    results = {}

    def record(label, val, ok):
        results[label] = val
        if not ok:
            raise ArithmeticError(f"{label} failed: {val}")

    with prog.stage("[1/5] Closed-form prices and finite-horizon hedge", 3) as up:
        with Engine(30, 512, 2, backend=backend) as e:
            results["backend"] = e.backend.name
            s = e.surface(Shape(0.5, 4, 0, 0), 0.24, 0.24)
            k = np.array([85.0, 95.0, 100.0, 113.0])
            q = s.quote(100.0, k, 30)
            ref = black(100.0, k, 30 / 365, 0.24, 1)
            diff = float(np.max(abs(q[:, 0] - ref)))
            record("black_max_price_error", diff, diff < 1e-9)
            v = 0.24**2 / 365.0
            h = (black(100 * np.exp(v), k, 30 / 365, 0.24, 1) - ref) / (
                100 * np.expm1(v)
            )
            diff = float(max(abs(q[:, 1] - h)))
            record("black_horizon_hedge_max_error", diff, diff < 1e-8)
            up(1, "deterministic volatility limit")
            base = e.surface()
            cp = base.quote(100, k, 30, 1)
            pp = base.quote(100, k, 30, -1)
            diff = float(max(abs((cp[:, 0] - pp[:, 0]) - (100 - k))))
            record("call_put_price_parity", diff, diff < 1e-9)
            diff = float(max(abs(cp[:, 1] - pp[:, 1] - 1)))
            record("call_put_hedge_parity", diff, diff < 1e-8)
            up(2, "put-call parity")
            mix = Mixture([s, base], [0.4, 0.6])
            qq = mix.quote(100, k, 30, 1)
            diff = float(max(abs(qq[:, 0] - (0.4 * q[:, 0] + 0.6 * cp[:, 0]))))
            record("regime_price_linearity", diff, diff < 1e-10)
            up(3, "positive mixture")
    with prog.stage("[2/5] Wings and calendar grid", 3) as up:
        with Engine(365, 512, 1, backend=backend) as e:
            stressed = e.surface(Shape(0.1, 4, 2.5, -0.85), 0.45, 0.24, 16)
            strikes = np.linspace(35, 165, 53)
            days = [1, 7, 30, 90, 180, 365]
            corrected, raw = calendar_calls(stressed, 100, strikes, days)
            # An evenly spaced butterfly must have a nonnegative price.
            butterfly = float(np.diff(raw, n=2, axis=1).min())
            record("min_raw_butterfly_points", butterfly, butterfly >= -1e-9)
            up(1, "raw butterflies")
            results["min_raw_calendar_points"] = float(np.diff(raw, axis=0).min())
            diff = float(np.diff(corrected, axis=0).min())
            record("min_envelope_calendar_points", diff, diff >= -1e-12)
            butterfly2 = float(np.diff(corrected, n=2, axis=1).min())
            record("min_envelope_butterfly_points", butterfly2, butterfly2 >= -1e-9)
            results["max_calendar_adjustment_points"] = float(np.max(corrected - raw))
            results["largest_raw_call_strike_increase"] = float(
                np.max(np.diff(raw, axis=1))
            )
            up(2, "daily convex-order envelope")
            results["mean_reversion_expected_vol_units"] = {
                str(d): float(
                    np.sqrt(0.24**2 + (0.45**2 - 0.24**2) * np.exp(-16 * d / 365))
                )
                for d in [0, 1, 30, 180, 365]
            }
            wing_k = np.array([1.6, 1.8, 2.0])
            vols = hagan(100.0, wing_k, 1.0, 0.25, 0.5, -0.75, 1.5)
            results["hagan_example_butterfly_points"] = float(
                np.diff(black(100.0, wing_k, 1.0, vols, -1), n=2)[0]
            )
            results["model_example_wing_butterfly_points"] = float(
                np.diff(stressed.quote(100.0, wing_k, 365, -1, hedge=False)[:, 0], n=2)[
                    0
                ]
            )
            results["variance_shock_half_life_days"] = float(365 * np.log(2) / 16)
            up(3, "initial variance curve")
    with prog.stage("[3/5] Signed-rate domain | ECB observations", 2) as up:
        _, _, rates = load()
        rate = np.array([float(r["rate_percent"]) / 100 for r in rates])
        up(1, f"{len(rate)} historical euro short-term rates")
        with Engine(30, 512, 2, backend=backend) as e:
            s = e.surface(
                Shape(0.2, 8, 1.4, -0.6), 0.006, 0.006, kappa=12, mode="normal"
            )
            ks = rate[:, None] + np.array([-0.003, 0, 0.003])
            c = s.quote(rate[:, None], ks, 30, 1)
            p = s.quote(rate[:, None], ks, 30, -1)
            err = float(np.max(abs(c[..., 0] - p[..., 0] - (rate[:, None] - ks))))
            record(
                "negative_rate_max_parity_error",
                err,
                err < 1e-12 and np.isfinite(c).all() and np.all(c[..., 0] >= 0),
            )
            pure = e.surface(Shape(0.5, 0, 0, 0), 0.006, 0.006, mode="normal")
            q = pure.quote(-0.005, -0.005, 30)
            ref = 0.006 * np.sqrt(30 / 365) / np.sqrt(2 * np.pi)
            record(
                "bachelier_atm_error", float(abs(q[0] - ref)), abs(q[0] - ref) < 1e-12
            )
        results["negative_rate_observations"] = int(np.sum(rate < 0))
        results["rate_min_max_percent"] = [
            float(100 * rate.min()),
            float(100 * rate.max()),
        ]
        up(2, "signed forwards and strikes")
    with prog.stage("[4/5] Short-maturity skew and time-step sensitivity", 3) as up:
        strikes = np.exp(np.array([-0.002, 0.002]))
        ts = np.array([1, 3, 7, 14])
        measurements = {}
        for i, steps in enumerate([2, 4, 8]):
            with Engine(14, 2048, steps, backend=backend) as e:
                s = e.surface(Shape(0.12, 8, 1.7, -0.72), 0.24, 0.24)
                q = s.quote(1.0, strikes, ts[:, None], hedge=False)[..., 0]
                vols = iv(1.0, strikes, ts[:, None] / 365, q, 1)
                skew = (vols[:, 1] - vols[:, 0]) / 0.004
                measurements[str(steps)] = {str(t): float(v) for t, v in zip(ts, skew)}
            up(i + 1, f"{steps} substeps per day")
        results["atm_log_strike_skew_scenarios"] = measurements
    with prog.stage("[5/5] Numerical convergence and device agreement", 4) as up:
        quotes = []
        for i, (n, seed) in enumerate([(512, 1729), (2048, 1729), (2048, 8101)]):
            with Engine(30, n, 2, seed, backend=backend) as e:
                q = e.surface().quote(100, [95, 100, 105], 30)
                quotes.append(q)
            up(i + 1, f"{n} paths, scramble {seed}")
        results["independent_scramble_max_price_points"] = float(
            np.max(abs(quotes[2][:, 0] - quotes[1][:, 0]))
        )
        results["independent_scramble_max_hedge_difference"] = float(
            np.max(abs(quotes[2][:, 1] - quotes[1][:, 1]))
        )
        results["512_to_2048_max_price_points"] = float(
            np.max(abs(quotes[0][:, 0] - quotes[1][:, 0]))
        )
        if results["backend"] == "cuda":
            with Engine(30, 2048, 2, 1729, "cpu") as e:
                cpu = e.surface().quote(100, [95, 100, 105], 30)
            err = float(np.max(abs(cpu - quotes[1])))
            record("cpu_cuda_max_abs_error", err, err < 2e-8)
            # Include normal-mode code paths on exactly the same Gaussian inputs.
            with (
                Engine(30, 512, 2, 1729, "cpu") as c,
                Engine(30, 512, 2, 1729, "cuda") as g,
            ):
                settings = dict(spot_vol=0.006, long_vol=0.007, mode="normal")
                aa = c.surface(**settings).quote(-0.005, [-0.007, -0.005, 0.002], 30)
                bb = g.surface(**settings).quote(-0.005, [-0.007, -0.005, 0.002], 30)
                err = float(np.max(abs(aa - bb)))
                record("normal_cpu_cuda_max_abs_error", err, err < 2e-8)
        else:
            results["cpu_cuda_max_abs_error"] = None
        with Engine(220, 64, 1, 1729, backend) as e:
            fast = e.surface().means.copy()
            e.fft_threshold = 100000
            e.key = None
            slow = e.surface().means
            err = float(np.max(np.abs(slow - fast)))
            record("fft_direct_max_absolute_error", err, err < 5e-11)
        up(4, "complete")
    return results
