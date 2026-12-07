"""Turn verified exchange panels into compact decision-state and cash-flow arrays."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from sabrcurve.exec_model import cash
from .data import common, take
from .policy import prepare_open, coordinates, physics
from .history import past_liquidity

def extract(job):
    path,cache,out=job
    records={}
    with np.load(path,allow_pickle=False) as z:
        data={}
        for step in (1,2):
            prefix=f'{step}_'
            temp={k[len(prefix):]:z[k] for k in z.files if k.startswith(prefix)}
            if temp:
                m=common(temp)
                if m.any(): data[step]=take(temp,m)
    lag=past_liquidity(cache,path.stem,data) if data else {}
    for step,d in data.items():
        dt,exit_=d['date'].astype('i4'),d['close_date'].astype('i4')
        daily_open={}
        for j in range(3):
            o=prepare_open(d,j,step)
            c,ok=cash(d,j,o['sign'])
            if not ok.all() or not np.isfinite(c).all(): raise ValueError('Invalid eligible cash flows')
            y=coordinates(o,c)
            x=np.column_stack((o['X'],lag[step][:,j],np.full(len(dt),step))).astype('f4')
            daily_open[j]=dict(X=x, y=y,phys=physics(o), cash=c, ds=o['ds'],dh=o['dh'],
                               sign=o['sign'],qratio=o['qratio'],width=o['width'],offset=o['offset'],
                               same=(o['side']==o['hs']),distance=o['distance'],risk=o['risk'])
        prefix=f'{step}_'
        for k in daily_open[0]:
            records[prefix+k]=np.stack([daily_open[j][k] for j in range(3)],axis=1)
        for key,value in dict(date=dt,exit=exit_,held=d['held'],series=d['series'],strike=d['strike'],
                              side=d['side'],hedge_strike=d['h_strike'],hedge_side=d['h_side'],
                              gap=d['gap'],target_ask=d['ask'],target_exit_bid=d['bid1'],
                              tx_bid0=d['tx_bid0'],tx_ask0=d['tx_ask0'],tx_bid1=d['tx_bid1'],tx_ask1=d['tx_ask1'],
                              hedge_bid0=d['h_bid'],hedge_exit_ask=d['h_ask1'],forward=d['forward']).items():
            records[prefix+key]=value
    tmp=out/(path.stem+'.tmp.npz')
    np.savez_compressed(tmp,**records)
    tmp.replace(out/path.name)
    return path.stem

def run(cache,panels,out,jobs=4):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    tasks=[(p,cache,out) for p in sorted(Path(panels).glob('??????.npz')) if not (out/p.name).exists()]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        futures=[pool.submit(extract,t) for t in tasks]
        for i,job in enumerate(as_completed(futures),1):
            m=job.result()
            if i%20==0 or i==len(tasks): print(f'Opening features {i}/{len(tasks)} ({m})',flush=True)

if __name__=='__main__':
    import sys
    run(*sys.argv[1:4], jobs=int(sys.argv[4]) if len(sys.argv)>4 else 4)
