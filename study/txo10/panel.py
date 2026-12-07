"""Join contemporaneous risk, feasible expert holdings and the original TXO cash ledger."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
from better_sabr_txo.data import common
from sabrcurve.backend import select
from sabrcurve.exec_model import basis, policy
from sabrcurve.exec_fit import inputs
from sabrcurve.exec_run import frozen
from sabrcurve.exec_train import coefficients
from sabrcurve.progress import Progress

FAMILIES=('bartlett','cost_bartlett','risk_bartlett')

def priors(d,year,horizon,device,fit):
    pack=inputs(d,horizon,device,Progress('off'),opening_only=True)
    ph=[];pq=[];sc=[]
    for j,s in enumerate(pack['state'][:3]):
        means_h=[];means_q=[]
        for family in FAMILIES:
            bb=basis(s,family)
            if year<2019:
                # No pre-2019 control coefficients are taken from the published 2019 fit.
                h,q=policy(bb,np.zeros(bb[3].shape[1]+bb[4].shape[1]))
            else:
                rules=[r for r in fit['rules'].values() if r['family']==family and r['choice'] in (j,3,4)]
                hs=[];qs=[]
                for r in rules:
                    hh,qq=policy(bb,coefficients(fit,r,year))
                    hs.append(hh);qs.append(qq)
                h=np.mean(hs,axis=0);q=np.mean(qs,axis=0)
            means_h.append(h);means_q.append(q)
        ph.append(np.stack(means_h,1));pq.append(np.stack(means_q,1))
        sc.append(np.column_stack([s[k] for k in ('scenario_h','scenario_q','scenario_risk','scenario_bh','scenario_bq','scenario_brisk','empirical_t','empirical_h','nd','nh','prior','old_h','old_q')]))
    return dict(bh=np.stack(ph,axis=1),bq=np.stack(pq,axis=1),phys=np.stack(sc,axis=1),
                physical=pack['index'][3],canonical=pack['index'][4])

def panel_month(job):
    panels,history,anchors,features,out,mo=job
    result={};dev=select('cpu');fit=frozen()
    try:
        with np.load(panels/(mo+'.npz')) as r,np.load(history/(mo+'.npz')) as hist,np.load(anchors/(mo+'.npz')) as an,np.load(features/(mo+'.npz')) as fe:
            for h in (1,2):
                p=f'{h}_'
                if p+'date' not in r:continue
                raw={k[len(p):]:r[k] for k in r.files if k.startswith(p)}
                raw.update({k[len(p):]:hist[k] for k in hist.files if k.startswith(p)})
                mask=common(raw)
                if not mask.any():continue
                d={k:v[mask] for k,v in raw.items()}
                dt=d['date'].astype('i4');n=len(dt)
                a=priors(d,int(mo[:4]),h,dev,fit)
                def rows(k):return np.column_stack((d[k],d['h_'+k]))
                def bp(x):return x*10000/d['forward'][:,None]
                mark=rows('settle');mark=np.where(np.isfinite(mark)&(mark>0),mark,rows('mark'))
                codes=np.stack((rows('strike'),rows('side')),axis=-1)
                a.update(codes=codes,ds=rows('delta'),iv=rows('iv'),z=rows('z'),mark=bp(mark),ask=bp(rows('ask')),bid=bp(rows('bid')),
                         vol=rows('volume'),oi=rows('oi'),vega=rows('vega'),gamma=rows('gamma'),days=d['days'],f=d['forward'],
                         sabr=np.column_stack((d['atm'],d['rho'],d['nu'])),mark_sabr=bp(rows('mark')),
                         risk=np.maximum(12.,1e4*d['atm']*np.sqrt(h/252)),date=dt,exit=d['close_date'].astype('i4'),series=d['series'],
                         held=d['held'],baseh=an[p+'h'],baseq=an[p+'q'],sign=fe[p+'sign'],
                         cash=fe[p+'cash'],lag=fe[p+'X'][:,:,-6:-1],width=d['tx_ask0']-d['tx_bid0'],
                         future=np.column_stack([d[k] for k in ('tx0','tx_open','tx_high','tx_low','tx_last','tx_settle','next_tx')]),
                         book=np.column_stack((d['book_stats'],d['other_book_stats'])),horizon=np.full(n,h,'i1'))
                np.testing.assert_array_equal(d['strike'],fe[p+'strike']);np.testing.assert_array_equal(dt,fe[p+'date'])
                np.testing.assert_array_equal(d['held'],fe[p+'held'])
                result.update({p+k:v for k,v in a.items()})
    finally:dev.close()
    tmp=out/(mo+'.tmp.npz');np.savez_compressed(tmp,**result);tmp.replace(out/(mo+'.npz'))
    return mo

def build(panels,history,anchors,features,out,jobs,overwrite=False):
    ps,hi,an,fe,dest=map(Path,(panels,history,anchors,features,out));dest.mkdir(exist_ok=True,parents=True)
    months=[p.stem for p in sorted(ps.glob('??????.npz')) if overwrite or not (dest/p.name).exists()]
    with ProcessPoolExecutor(jobs) as ex:
        futures=[ex.submit(panel_month,(ps,hi,an,fe,dest,m)) for m in months]
        for i,f in enumerate(as_completed(futures),1):
            mo=f.result()
            if i%40==0 or i==len(months):print('Opening panels',i,len(months),mo,flush=True)
