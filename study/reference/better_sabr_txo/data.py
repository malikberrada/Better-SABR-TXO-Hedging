"""Common trading universe, future-side orientation and market inputs."""
from pathlib import Path
import numpy as np
from sabrcurve.exec_model import cash
from sabrcurve.quoted import option_fee


def load_panels(directory, horizon, start, end):
    prefix = f'{horizon}_'
    parts = {}
    for path in sorted(Path(directory).glob('??????.npz')):
        if not start <= path.stem <= end:
            continue
        with np.load(path, allow_pickle=False) as block:
            for key in block.files:
                if key.startswith(prefix):
                    parts.setdefault(key[len(prefix):], []).append(block[key])
    if not parts:
        raise ValueError('No qualifying monthly inputs')
    return {key: np.concatenate(value) for key, value in parts.items()}


def take(d, selection):
    return {k: v[selection] for k,v in d.items()}


def orientation(d,j,fine=False):
    vkey = 'fine_vega' if fine else 'vega'
    dkey = 'fine_delta' if fine else 'delta'
    bid, ask = d['h_bid'][:,j],d['h_ask'][:,j]
    cost = (ask-bid+option_fee(ask,bid))/np.maximum(1,(ask+bid)*0.5)
    ratio = np.clip(d[vkey] / np.maximum(d['h_'+vkey][:,j],1e-8),0,2)
    q = ratio/(1+2*cost)
    return np.sign(np.clip(d[dkey]-q*d['h_'+dkey][:,j],-3,3)), ratio


def common(d):
    ok = np.ones(len(d['days']),dtype=bool)
    for j in range(3):
        for fine in (False, True):
            sg, _ = orientation(d,j,fine)
            ok &= cash(d,j,sg)[1]
    return ok
