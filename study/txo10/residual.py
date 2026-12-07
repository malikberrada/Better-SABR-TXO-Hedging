"""Conditional second moments of net hedge errors with known entry premia removed and restored."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from better_sabr_txo.data import common
from sabrcurve.backend import select
from sabrcurve.exec_fit import inputs
from sabrcurve.exec_model import basis,policy
from sabrcurve.exec_run import frozen
from sabrcurve.exec_train import coefficients
from sabrcurve.progress import Progress
from .joint import read_block,loss,concatenate,project
from .candidates import subset


def anchors_month(job):
    raw,hist,dest,mo=job;cpu=select('cpu');result={};cfg=frozen();year=int(mo[:4])
    used=(('risk_bartlett',.5),('cost_bartlett',.06))
    try:
        with np.load(raw/(mo+'.npz')) as z,np.load(hist/(mo+'.npz')) as past:
            for hor in (1,2):
                p=f'{hor}_'
                if p+'date' not in z:continue
                d={k[len(p):]:z[k] for k in z.files if k.startswith(p)}
                d.update({k[len(p):]:past[k] for k in past.files if k.startswith(p)})
                mask=common(d)
                if not mask.any():continue
                d=subset(d,mask);pack=inputs(d,hor,cpu,Progress('off'),opening_only=True)
                ah=[];aq=[]
                for j,st in enumerate(pack['state'][:3]):
                    hv=[];qv=[]
                    for family,reg in used:
                        key=f'{family}/3/{reg}/rolling/scaled';r=cfg['rules'][key];bb=basis(st,family)
                        coef=coefficients(cfg,r,year) if year>=2019 else np.zeros(bb[3].shape[1]+bb[4].shape[1]);h,q=policy(bb,coef);hv.append(h);qv.append(q)
                    ah.append(np.stack(hv,-1));aq.append(np.stack(qv,-1))
                result.update({p+'h':np.stack(ah,axis=1),p+'q':np.stack(aq,axis=1),p+'held':d['held'],p+'date':d['date'].astype('i4')})
    finally:cpu.close()
    np.savez_compressed(dest/(mo+'.npz'),**result)
    return mo

def anchors(raw,history,out,jobs):
    raw,hi,out=map(Path,(raw,history,out));out.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(jobs) as pool:
        fs=[pool.submit(anchors_month,(raw,hi,out,p.stem)) for p in sorted(raw.glob('??????.npz')) if p.stem>='200801' and not(out/p.name).exists()]
        for i,f in enumerate(as_completed(fs),1):
            mo=f.result()
            if i%60==0 or i==len(fs):print('Conditional anchors',i,mo,flush=True)

def read_anchors(directory,lo,hi,h,which):
    pieces=[];p=f'{h}_'
    for path in sorted(Path(directory).glob('??????.npz')):
        if not lo<=int(path.stem)<hi:continue
        with np.load(path) as z:
            if p+'date' not in z:continue
            mask=~z[p+'held'] if which=='dev' else z[p+'held'];
            if mask.any():pieces.append({k:z[p+k][mask] for k in ('date','h','q')})
    return concatenate(pieces)

def design(d,a):
    np.testing.assert_array_equal(d['date'],a['date']);r=d['risk'][:,None]
    # A cost-aware and a risk-aware rolling Bartlett, plus the established spread-leg hedge.
    # The averaging is within one physical hedge contract throughout.
    ah=.3*(a['h'][:,:,0]+a['h'][:,:,1])+.4*d['legacy_h']; aq=.3*(a['q'][:,:,0]+a['q'][:,:,1])+.4*d['legacy_q']
    x=d['X'];debit=1.001*d['rate'];credit=.999*x[:,:,19]
    base=np.concatenate((x,d['S'][:,:,13:],np.stack((ah,aq,a['h'][:,:,0]-a['h'][:,:,1],a['q'][:,:,0]-a['q'][:,:,1],d['penalty'],debit,credit,d['phys_risk']/r),axis=-1)),axis=-1)
    return dict(feat=np.nan_to_num(base).clip(-12,12).astype('f4'),ah=ah,aq=aq,debit=debit,credit=credit)

def learn(d,x):
    if d['held'].any():raise ValueError('Reserved target in residual fit')
    c=d['cash']/d['risk'][:,None,None];t,u,v=c.transpose(2,0,1);dh=d['dh'];b=x['credit'];a=x['debit']
    ev=(t+a)+u*x['ah']+(v-b)*x['aq'];iv=v-b-dh*u
    y=np.stack((u,iv,ev,u*u,iv*iv,u*iv,u*ev,iv*ev,ev*ev),-1)
    legcode=d['hedge_strike']+.01*d['hedge_side'];distinct=np.column_stack((np.ones(len(t),bool),legcode[:,1]!=legcode[:,0],(legcode[:,2]!=legcode[:,0])&(legcode[:,2]!=legcode[:,1])))
    i,j=np.where(distinct)
    if len(i)>48000:
        ids=np.sort(np.random.default_rng(61712).choice(len(i),48000,replace=False));i=i[ids];j=j[ids]
    yy=y[i,j];xx=x['feat'][i,j];r=d['risk'][i];step=np.unique(d['date'],return_inverse=True)[1][i]
    w=np.exp(-np.log(2)*(step.max()-step)/650)*np.sqrt(np.clip(r/80,.3,4))/distinct.sum(1)[i];lim=np.maximum(.15,np.quantile(np.abs(yy),.995,axis=0));yy=np.clip(yy,-lim,lim)
    sy=np.maximum(.035,yy.std(axis=0));yy=yy/sy
    tree=ExtraTreesRegressor(n_estimators=26,min_samples_leaf=65,max_depth=12,max_features=.80,n_jobs=1,random_state=71263)
    tree.fit(xx,yy,sample_weight=w)
    return tree,sy

def boxed(g,gu,gv,uu,uv,vv,ah,aq,dh,sg,lam):
    # Increments are expressed in the actual signed future ratio and short option quantity.
    # Transform the delta-adjusted coordinates, then enumerate the interior and all four edges.
    u=gu;v=gv+dh*gu;C=uv+dh*uu;D=vv+2*dh*uv+dh*dh*uu;A=uu
    A=np.maximum(A,.015);D=np.maximum(D,.015);C=np.clip(C,-.98*np.sqrt(A*D),.98*np.sqrt(A*D))
    A=A+lam;D=D+lam*(.25+dh**2);C=C+lam*dh
    C=np.clip(C,-.99*np.sqrt(A*D),.99*np.sqrt(A*D));det=A*D-C*C
    hlo=np.minimum(0,3*sg)-ah;hhi=np.maximum(0,3*sg)-ah;qlo=-aq;qhi=2-aq
    x0=np.clip((C*v-D*u)/det,hlo,hhi);y0=np.clip((C*u-A*v)/det,qlo,qhi)
    candidates=[(x0,y0),(hlo,np.clip(-(v+C*hlo)/D,qlo,qhi)),(hhi,np.clip(-(v+C*hhi)/D,qlo,qhi)),(np.clip(-(u+C*qlo)/A,hlo,hhi),qlo),(np.clip(-(u+C*qhi)/A,hlo,hhi),qhi)]
    scores=np.stack([g+2*(u*x+v*y)+A*x*x+2*C*x*y+D*y*y for x,y in candidates],-1);ix=scores.argmin(-1)[...,None]
    hh=np.take_along_axis(np.stack([p[0] for p in candidates],-1),ix,-1)[...,0]+ah;qq=np.take_along_axis(np.stack([p[1] for p in candidates],-1),ix,-1)[...,0]+aq
    return project(sg,hh),np.clip(qq,0,2),scores.min(-1)

def all_positions(d,x,m):
    u,v,e,A,B,C,P,Q,R=m.transpose(2,0,1);b=x['credit'];diff=b*x['aq']-x['debit'];ah=x['ah'];aq=x['aq'];dh=d['dh'];sg=d['sg'];r=np.arange(len(ah))
    for weight in (.25,.75):
        # Shrink the directional drift estimates, as their statistical precision is lower than local hedge slopes.
        U=u*weight;V=v*weight
        gu=P+diff*U;gv=Q+diff*V+b*e+b*diff;EB=R+2*diff*e+diff*diff
        for lam in (.06,.35,1.2):
            hh,qq,score=boxed(EB,gu,gv,A,C+b*U,B+2*b*V+b*b,ah,aq,dh,sg,lam)
            net=d['phys_risk']**2/d['risk'][:,None]**2;physical=d['physical'];tie=.02*(np.arange(3)[None,:]!=physical[:,None])
            for route in ('physical','spread','mixed','conditional'):
                if route=='physical':j=physical
                elif route=='spread':j=np.full(len(r),2,'i1')
                else:j=np.argmin(score+(.75 if route=='mixed' else .16)*net+tie,axis=1)
                yield f'residual/{weight}/{lam}/{route}',(hh[r,j],qq[r,j],j)

def prediction_year(job):
    states,anchor,out,year,h=job;lo=(year-5)*100+1;hi=(year+1)*100+1;boundary=year*100+1
    d=read_block(states,lo,boundary,h,'dev');a=read_anchors(anchor,lo,boundary,h,'dev');mask=d['exit']<boundary*100+1
    d=subset(d,mask);a=subset(a,mask);x=design(d,a);tree,scale=learn(d,x);audit=np.array([len(d['date']),d['exit'].max(),d['held'].sum()]);del x,d,a
    for which in ('dev','held'):
        d=read_block(states,boundary,hi,h,which);a=read_anchors(anchor,boundary,hi,h,which);x=design(d,a);f=x['feat'];pred=tree.predict(f.reshape(-1,f.shape[-1])).reshape(*f.shape[:2],-1)*scale
        np.savez_compressed(out/f'forecast_{year}_{h}_{which}.npz',m=pred.astype('f4'),date=d['date'],audit=audit)
        if which=='dev':
            dt,g,n=np.unique(d['date'],return_inverse=True,return_counts=True);ex=np.zeros(len(dt),int);np.maximum.at(ex,g,d['exit']);names=[];sse=[]
            for key,(hh,qq,jj) in all_positions(d,x,pred.astype('f4')):
                e=loss(d,hh,qq,jj);names.append(key);sse.append(np.bincount(g,weights=e**2))
            np.savez_compressed(out/f'res_{year}_{h}.npz',date=dt,n=n,exit=ex,names=np.array(names),sse=np.column_stack(sse))
    return year,h

def run(states,anchor,out,jobs,first=2014,last=2026):
    out=Path(out);out.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(jobs) as pool:
        fs=[pool.submit(prediction_year,(states,anchor,out,y,h)) for y in range(first,last+1) for h in (1,2) if not (out/f'forecast_{y}_{h}_held.npz').exists()]
        for f in as_completed(fs):print('Conditional residual forecast',f.result(),flush=True)
