"""Finite opening-time policy menu and purged quarterly development scoring."""
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
from .joint import SPECS,fit,positions,read_block,month_shift,quad,choose,loss,project
from txo09.positions import positions as previous

def subset(d,ix):return {k:v[ix] for k,v in d.items()}

def moments_for(moments,states,lo,hi,h,which):
    pieces={}
    p=f'{h}_'
    for path in sorted(Path(states).glob('??????.npz')):
        if not lo<=int(path.stem)<hi:continue
        with np.load(path,allow_pickle=False) as z:
            if p+'date' not in z:continue
            mask=~z[p+'held'] if which=='dev' else z[p+'held']
        if not mask.any():continue
        with np.load(Path(moments)/path.name,allow_pickle=False) as zz:
            for kk in zz.files:
                if kk.startswith(p):pieces.setdefault(kk[len(p):],[]).append(zz[kk][mask])
    return {k:np.concatenate(v) for k,v in pieces.items()}

def enumerate_policies(d,m,weights):
    n=len(d['date']);row=np.arange(n);spread=np.full(n,2,'i1')
    bh=d['ah'][:,:,0];bq=d['aq'][:,:,0];ph=d['ah'][:,:,1];pq=d['aq'][:,:,1]
    lh=d['legacy_h'];lq=d['legacy_q']
    prior_h,prior_q=previous(lh[:,2],lq[:,2],d['sg'][:,2],d['rate'][:,0]*d['risk'],np.zeros(n),d['risk'])
    yield 'release07',(lh[:,2],lq[:,2],spread)
    yield 'release09',(prior_h,prior_q,spread)
    smooth={}
    for noise in (.35,.9,1.6):
        for shrink in (.12,.75,3.):
            smooth[noise,shrink]=quad(d,m,shrink,noise)
    rh,rq,est=smooth[.9,.75]
    routes=('physical','canonical','spread','hybrid','quotes')
    for route in routes:
        yield 'bank/'+route,choose(d,bh,bq,route,est)
        yield 'physics/'+route,choose(d,ph,pq,route,est)
    for (noise,shrink),(hh,qq,var) in smooth.items():
        for route in ('physical','spread','hybrid','quotes'):
            for w in (.35,.8):
                key=f'liquidation/{noise}/{shrink}/{route}/{w}'
                yield key,choose(d,bh+w*(hh-bh),bq+w*(qq-bq),route,var)
    for spec in SPECS:
        hh,qq=positions(d,weights[spec])
        for route in ('physical','spread','hybrid','quotes'):
            yield f'joint/{spec}/{route}',choose(d,hh,qq,route,est)
            yield f'jointquote/{spec}/{route}',choose(d,.65*hh+.35*rh,.65*qq+.35*rq,route,est)
        # Protect the liquid target trades while retaining a stronger response to highly displaced quotes.
        g=np.clip(.25+.8*d['rate']+.35*d['spread'],.25,1.)
        yield f'guard/{spec}',choose(d,bh+g*(hh-bh),bq+g*(qq-bq),'physical',est)
    # Correction for the conditional hedge's residual risk: fixed shifts in both dimensions.
    # Changes in q are accompanied by a finite-delta offset on the very same hedge.
    for excess in (.4,1.):
        for scale in (.3,.7):
            pay=d['rate']
            # Rich hedge bids favour selling the hedge. Wide hedge offers raise expected buy-back costs.
            net=d['X'][:,:,19]-.6*d['X'][:,:,18]
            q=np.clip(bq+scale*np.tanh(net)*(1+excess*pay),0.,2.)
            h=project(d['sg'],bh-d['dh']*(q-bq)-.13*pay)
            for route in ('physical','hybrid'):
                yield f'premium/{excess}/{scale}/{route}',choose(d,h,q,route,est)
    # Retain the strongest responses on the spread leg and allow the underlying physical router elsewhere.
    adjust_h=bh.copy();adjust_q=bq.copy();adjust_h[:,2]=prior_h;adjust_q[:,2]=prior_q
    for route in ('physical','hybrid','quotes'):
        yield 'prior09/'+route,choose(d,adjust_h,adjust_q,route,est)

def quarter_job(job):
    states,moments,out,y,h=job
    lo=(y-5)*100+1;hi=(y+1)*100+1
    hist=read_block(states,lo,hi,h,'dev')
    m=moments_for(moments,states,y*100+1,hi,h,'dev')
    d=subset(hist,hist['date']//10000==y)
    daily=[];counts=[];exits=[];dates=[];ids=None;audits=[]
    for month in (1,4,7,10):
        start=y*100+month;end=month_shift(start,3)
        train=(hist['date']//100>=month_shift(start,-60))&(hist['exit']<start*100+1)
        tr=subset(hist,train)
        if len(tr['date'])<60 or tr['held'].any() or tr['exit'].max()>=start*100+1:raise ValueError('Quarterly fitting universe')
        coeff={k:fit(tr,s) for k,s in SPECS.items()}
        payload={}
        for k,(v,ix) in coeff.items():payload[k]=v;payload[k+'_anchor']=np.array(ix)
        np.savez_compressed(out/f'weights_{start}_{h}.npz',**payload)
        audits.append(dict(cutoff=start*100+1,n=len(tr['date']),last_exit=int(tr['exit'].max()),reserved=int(tr['held'].sum())))
        sel=(d['date']//100>=start)&(d['date']//100<end)
        if not sel.any():continue
        te=subset(d,sel);mu=subset(m,sel)
        dt,g,n=np.unique(te['date'],return_inverse=True,return_counts=True)
        ex=np.zeros(len(dt),int);np.maximum.at(ex,g,te['exit'])
        sums=[];names=[]
        for name,(hh,qq,jj) in enumerate_policies(te,mu,coeff):
            if np.any(np.abs(hh)>3.000001) or np.any(qq<0) or np.any(qq>2.000001):raise ValueError('Position out of bounds')
            e=loss(te,hh,qq,jj)
            if not np.isfinite(e).all():raise ValueError('Nonfinite development score')
            sums.append(np.bincount(g,weights=e**2));names.append(name)
        if ids is None:ids=names
        if ids!=names:raise ValueError('Menu order')
        daily.append(np.column_stack(sums));dates.append(dt);counts.append(n);exits.append(ex)
    np.savez_compressed(out/f'dev_{y}_{h}.npz',names=np.array(ids),date=np.concatenate(dates),exit=np.concatenate(exits),
        n=np.concatenate(counts),sse=np.vstack(daily))
    (out/f'fit_{y}_{h}.json').write_text(json.dumps(audits,indent=2)+'\n')
    return y,h

def train_all(states,moments,out,jobs,first=2011,last=2026):
    out=Path(out);out.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(jobs) as pool:
        fs=[pool.submit(quarter_job,(states,moments,out,y,h)) for y in range(first,last+1) for h in (1,2)
            if not (out/f'fit_{y}_{h}.json').exists()]
        for f in as_completed(fs):print('Quarterly development',f.result(),flush=True)
