"""Premium-based hedge adjustment. All prices passed here are in basis points of the initial forward."""
import numpy as np

def positions(base_h, base_q, orientation, target_ask, target_mark, risk):
    """Adjust the normalized futures hedge, keeping the base short-option quantity.

    A positive h sells TX futures. The actual number of futures sold is h/4.
    risk is max(12, 10000 * ATM_vol * sqrt(horizon_sessions / 252)).
    """
    base_h, base_q, orientation, target_ask, target_mark, risk = np.broadcast_arrays(
        base_h, base_q, orientation, target_ask, target_mark, risk)
    if not all(np.isfinite(v).all() for v in (base_h, base_q, orientation, target_ask, target_mark, risk)):
        raise ValueError('A required opening observation is missing')
    if np.any(risk <= 0) or np.any(~np.isin(orientation, [-1, 0, 1])):
        raise ValueError('Invalid volatility scale or futures side')
    if np.any(base_h * orientation < -1e-10) or np.any(np.abs(base_h) > 3.00000001) or np.any((base_q < 0) | (base_q > 2)):
        raise ValueError('Base position outside the original signed box')
    paid = np.maximum(0., target_ask - target_mark)
    fraction = paid / np.maximum(15., risk)
    active = (fraction > .5) | (paid > 45.)
    requested_h = base_h - .25 * np.clip(fraction, 0, 4)
    adjusted_h = orientation * np.clip(orientation * requested_h, 0., 3.)
    return np.where(active, adjusted_h, base_h), base_q.copy()

def projected_bartlett(delta, hedge_delta, q, orientation):
    return orientation * np.clip(orientation * (delta - hedge_delta * q), 0, 3)
