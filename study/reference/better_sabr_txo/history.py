"""Previous regular-session liquidity for the nonreserved hedge contract."""
from collections import defaultdict,deque
from pathlib import Path
import numpy as np
from sabrcurve.confirm_data import months
from sabrcurve.durable_flow import monthly_flow
from sabrcurve.market import reserved

def past_liquidity(cache, month, data):
    y,m=map(int,(month[:4],month[4:]))
    idx=y*12+m-1-2
    start=f'{idx//12:04d}{idx%12+1:02d}'
    books={}
    for mm in months(max('200601',start),month):
        books.update(monthly_flow(cache,mm))
    wanted=defaultdict(set)
    for d in data.values():
        if not d: continue
        for day,ser,ks,cs in zip(d['date'],d['series'],d['h_strike'],d['h_side']):
            wanted[str(day)].update((str(ser),float(k),int(c)) for k,c in zip(ks,cs))
    history=defaultdict(lambda:deque(maxlen=20))
    lookup={}
    for day, book in sorted(books.items()):
        for key in wanted.get(day,()):
            arr=np.asarray(history[key])
            if not len(arr):
                lookup[(day,key)]=(0.,0.,0.,0.,0.)
                continue
            good=arr[:,0]>0
            valid=arr[good,1]
            lookup[(day,key)]=(np.log1p(len(arr)),np.mean(good), np.median(valid) if len(valid) else 0.,
                               np.max(valid[-5:]) if len(valid) else 0., np.quantile(valid,.9) if len(valid) else 0.)
        for key,bar in book.items():
            if reserved(key[1]): continue
            bid,ask,settle=bar[6:9]
            valid=np.isfinite(ask) and ask>0 and (not np.isfinite(bid) or bid<=ask) and np.isfinite(settle) and settle>0
            # Scale in basis points of strike, fully observable at the earlier close.
            excess=np.log1p(max(0.,(ask-settle)*1e4/key[1])) if valid else 0.
            history[key].append((float(valid),excess))
    return {step:np.asarray([[lookup[(str(day),(str(ser),float(k),int(c)))] for k,c in zip(ks,cs)]
                            for day,ser,ks,cs in zip(d['date'],d['series'],d['h_strike'],d['h_side'])],dtype=np.float32)
            for step,d in data.items() if d}
