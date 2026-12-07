"""Recover the frozen 0.7 hedge and prior-only features from regular-session books."""
import pickle
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
from sabrcurve.confirm_data import month_panel,months,plus_month
from sabrcurve.exec_history import BidAskHistory,NAMES
from sabrcurve.durable_flow import BookFlow
from sabrcurve.durable_pair import row_key
from sabrcurve.exec_model import state,basis,fit,policy,cash
from sabrcurve.exec_risk import option_scenarios,risk
from sabrcurve.exec_run import frozen
from sabrcurve.exec_train import coefficients
from sabrcurve.backend import select
from better_sabr_txo.data import take,common
from better_sabr_txo.panels import SEGMENT_ENDS

def snapshot(job):
    cache,out,month=job
    path=out/(month+'.pkl')
    days=month_panel(cache,month,month if month in SEGMENT_ENDS else plus_month(month))
    with path.open('wb') as f:pickle.dump(days,f,protocol=5)
    return month

def history_columns(hist,frame,data,source):
    flow=BookFlow(source)
    for step,d in data.items():
        for k in NAMES:
            d[k]=np.empty(len(d['date']))
            d['h_'+k]=np.empty(d['h_strike'].shape)
    for day,marks,_,info in frame:
        obs=hist.observe(day,marks,info,flow.day(day.date))
        keys={row_key(day,i):i for i in range(len(day.k))}
        for step,d in data.items():
            a,b=np.searchsorted(d['date'],day.date,'left'),np.searchsorted(d['date'],day.date,'right')
            if a==b:continue
            ids=slice(a,b)
            ii=np.array([keys[k] for k in zip(d['series'][ids],d['strike'][ids],d['side'][ids])])
            jj=np.array([[keys[(s,k,c)] for k,c in zip(ks,cs)] for s,ks,cs in zip(d['series'][ids],d['h_strike'][ids],d['h_side'][ids])])
            for key,v in obs.items():
                d[key][ids],d['h_'+key][ids]=v[ii],v[jj]

def add_histories(cache,panels,out,raw):
    stream=BidAskHistory()
    post=BidAskHistory()
    for m in months('200601','202612'):
        with np.load(panels/(m+'.npz'),allow_pickle=False) as z:
            data={}
            for h in (1,2):
                pre=f'{h}_'
                keys=('date','series','strike','side','h_strike','h_side')
                if pre+'date' in z:data[h]={k:z[pre+k] for k in keys}
        with (raw/(m+'.pkl')).open('rb') as f: frame=pickle.load(f)
        if '201801'<=m<='201812':
            history_columns(post,frame,{},cache)
        history_columns(stream if m<'201901' else post,frame,data,cache)
        fields={f'{h}_{k}':v for h,d in data.items() for k,v in d.items() if k in NAMES or k.removeprefix('h_') in NAMES}
        np.savez_compressed(out/(m+'.npz'),**fields)

def compute_basis(job):
    month,panels,hist,out=job
    dev=select('cpu')
    rule=frozen()['selected']['model']
    mats={}
    try:
        with np.load(panels/(month+'.npz')) as z,np.load(hist/(month+'.npz')) as zz:
            for hor in (1,2):
                pre=f'{hor}_'
                if pre+'date' not in z:continue
                d={k[len(pre):]:z[k] for k in z.files if k.startswith(pre)}
                d.update({k[len(pre):]:zz[k] for k in zz.files if k.startswith(pre)})
                ix=common(d)
                if not ix.any():continue
                d=take(d,ix)
                j=rule['choice']
                st=state(d,j,hor,dev)
                shocks=option_scenarios(d,None,hor,dev,False)
                hedge=option_scenarios(d,j,hor,dev,False)
                h,q,r,hb,qb,rb=risk(d,j,st,shocks,hedge,hor)
                st.update(scenario_h=h,scenario_q=q,scenario_risk=r,scenario_bh=hb,scenario_bq=qb,scenario_brisk=rb)
                b=basis(st,rule['family'])
                c,_=cash(d,j,b[-1])
                for k,v in zip(('ds','dh','q0','Q','H','sign'),b):
                    mats[pre+k]=v
                for k,v in dict(cash=c,sig=st['sig'],date=d['date'].astype(int),exit=d['close_date'].astype(int),held=d['held']).items():mats[pre+k]=v
    finally:dev.close()
    np.savez_compressed(out/(month+'.npz'),**mats)
    return month

def run_parallel(fn,args,jobs):
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        tasks=[pool.submit(fn,x) for x in args]
        for i,task in enumerate(as_completed(tasks),1):
            val=task.result()
            if i%36==0 or i==len(tasks):print(fn.__name__,i,len(tasks),val,flush=True)

def annual_anchors(bases,out):
    cfg=frozen();rule=cfg['selected']['model']
    for year in range(2006,2027):
        if year>=2019: coef=coefficients(cfg,rule,year)
        else:
            # Re-estimate the incumbent's algebra on prior nonreserved contemporaneously
            # available triples. Initial years use the uncorrected prior when data are sparse.
            arr={}
            for f in sorted(bases.glob('??????.npz')):
                if not year-4<=int(f.stem[:4])<year:continue
                with np.load(f) as z:
                    if '1_date' not in z:continue
                    use=(~z['1_held']) & (z['1_exit']<year*10000+101)
                    if use.any():
                        for k in ('ds','dh','q0','Q','H','sign','cash','sig'):
                            arr.setdefault(k,[]).append(z['1_'+k][use])
            coef=None
            if arr and sum(map(len,arr['ds']))>=300:
                a={k:np.concatenate(v) for k,v in arr.items()}
                s=dict(empirical_t=a['ds'],empirical_h=a['dh'],ds=a['ds'],dh=a['dh'],prior=a['q0'],
                       scenario_q=a['q0'],Q=a['Q'],B=a['H'],D=a['H'][:,:0],sign=a['sign'],sig=a['sig'])
                coef=fit(s,a['cash'],np.ones(len(a['ds']),bool),rule)
        for p in sorted(bases.glob(f'{year}??.npz')):
            dst={}
            with np.load(p) as z:
                for hor in (1,2):
                    pre=f'{hor}_'
                    if pre+'date' not in z: continue
                    b=tuple(z[pre+k] for k in ('ds','dh','q0','Q','H','sign'))
                    theta=coef if coef is not None else np.zeros(b[3].shape[1]+b[4].shape[1])
                    h,q=policy(b,theta)
                    dst[pre+'h'],dst[pre+'q']=h,q
            np.savez_compressed(out/p.name,**dst)

def build(cache,panels,root,jobs=6):
    cache,panels,root=map(Path,(cache,panels,root))
    raw,hist,bas,anchors=[root/k for k in ('snapshots','history','basis','anchors')]
    for path in (raw,hist,bas,anchors):path.mkdir(parents=True,exist_ok=True)
    mm=months('200601','202612')
    run_parallel(snapshot,[(cache,raw,m) for m in mm if not (raw/(m+'.pkl')).exists()],jobs)
    if any(not (hist/(m+'.npz')).exists() for m in mm):add_histories(cache,panels,hist,raw)
    run_parallel(compute_basis,[(m,panels,hist,bas) for m in mm if not (bas/(m+'.npz')).exists()],jobs)
    annual_anchors(bas,anchors)
    print('Annual 0.7 anchors complete',flush=True)
