"""Nonreserved, out-of-fold ensemble of feasible two-instrument hedge portfolios."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import json
import numpy as np
from scipy.optimize import minimize
from .joint import SPECS,positions,quad,project,choose,read_block,month_shift
from .candidates import moments_for,subset

def weights_at(root,quarter,h):
    with np.load(Path(root)/f'weights_{quarter}_{h}.npz',allow_pickle=False) as z:
        return {key:(z[key],int(z[key+'_anchor'])) for key in SPECS}

def components(d,m,coeff):
    bh=d['ah'][:,:,0];bq=d['aq'][:,:,0];sg=d['sg'];ds=d['X'][:,:,9];dh=d['dh']
    hs=[bh,d['ah'][:,:,1],d['ah'][:,:,2],d['legacy_h']];qs=[bq,d['aq'][:,:,1],d['aq'][:,:,2],d['legacy_q']]
    pay=d['rate']
    ah=d['legacy_h'].copy();aq=d['legacy_q'];g=(pay>.5)|(pay*d['risk'][:,None]>45)
    hs.append(np.where(g,project(sg,ah-.25*np.minimum(4,pay)),ah));qs.append(aq)
    for key in SPECS:
        hh,qq=positions(d,coeff[key]);hs.append(hh);qs.append(qq)
    est=None
    for noise in (.35,.9,1.6):
        for shrink in (.12,.75,3.):
            hh,qq,risk=quad(d,m,shrink,noise);hs.append(hh);qs.append(qq)
            if noise==.9 and shrink==.75:est=risk
    for q in (0.,.5,1.,1.5,2.):
        qq=np.full_like(bq,q);hs.append(project(sg,ds-dh*qq));qs.append(qq)
    for tilt in (-.45,.45):
        hs.append(project(sg,bh+tilt*np.minimum(4,pay)));qs.append(bq)
    return np.stack(hs,-1),np.stack(qs,-1),est

def descriptors(d,est):
    sc=d['risk'][:,None];s=d['X'];cost=d['rate'];bid=s[:,:,16];offer=s[:,:,18];rich=s[:,:,19]
    sg=d['sg'];same=s[:,:,3];side=s[:,:,1];vol=s[:,:,8];delta=s[:,:,9];dh=d['dh']
    inherited=d['physical'];r=np.arange(len(inherited))
    canonical=d['canonical']
    risk1=np.clip((d['phys_risk']/sc)**2,0,30);risk2=np.clip(est/sc**2,0,45)
    rel1=(risk1-risk1[r,inherited,None]).clip(-8,8);rel2=(risk2-risk2[r,inherited,None]).clip(-8,8)
    spread=d['spread'];lag=d['penalty']
    tag=(np.arange(3)[None,:]==inherited[:,None]).astype(int)
    shape=(np.arange(3)[None,:]==canonical[:,None]).astype(int)
    z=np.stack((np.ones_like(sg),tag,shape,side,same,sg,delta,dh,vol,s[:,:,4],s[:,:,5],s[:,:,6],s[:,:,7],cost,bid,offer,rich,spread,lag,
        rel1,rel2,np.sqrt(risk1+.01),np.sqrt(risk2+.01),s[:,:,25],s[:,:,26],s[:,:,27],cost*sg,cost*rich,cost*dh,
        cost*s[:,:,34],cost*s[:,:,38],offer*(1-same)*.5,rich*(1-same)*.5,offer*dh,bid*delta),axis=-1)
    # All groups are formed separately within each prospective physical option.
    cb=np.searchsorted([.05,.25,1.],cost);wb=np.searchsorted([.05,.25],spread)
    xb=np.searchsorted([.0,.7],vol);age=(s[:,:,7]>.7).astype(int)
    gr=np.stack((np.zeros_like(cb),cb,cb*2+(side>0),cb*2+(same<0),xb*4+cb,
        wb*4+cb,wb*2+(same<0),cb*2+age,tag*4+cb),axis=-1).astype('i1')
    return dict(Z=np.nan_to_num(z).clip(-12,12).astype('f4'),groups=gr,physical=inherited,canonical=canonical,
            risk=d['risk'],date=d['date'],qscore=est/np.maximum(15.,sc)**2,
            legacy_score=risk1,hs=d['hedge_strike'],cp=d['hedge_side'])

def build_dev_year(job):
    states,moments,weights,out,y,h=job
    d=read_block(states,y*100+1,(y+1)*100+1,h,'dev')
    m=moments_for(moments,states,y*100+1,(y+1)*100+1,h,'dev')
    for mo in (1,4,7,10):
        quarter=y*100+mo;end=month_shift(quarter,3)
        sel=(d['date']//100>=quarter)&(d['date']//100<end)
        if not sel.any():continue
        st,mu=subset(d,sel),subset(m,sel)
        hs,qs,risk=components(st,mu,weights_at(weights,quarter,h))
        c=st['cash'];e=c[:,:,0,None]+c[:,:,1,None]*hs+c[:,:,2,None]*qs
        x=descriptors(st,risk);x['exit']=st['exit']
        np.savez_compressed(out/f'{quarter}_{h}.npz',E=e.astype('f4'),**x)
    return y,h

def build_development(states,moments,weights,out,jobs,first=2011,last=2026):
    out=Path(out);out.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(jobs) as pool:
        fs=[pool.submit(build_dev_year,(states,moments,weights,out,y,h)) for y in range(first,last+1) for h in (1,2) if not (out/f'{y}10_{h}.npz').exists()]
        for f in as_completed(fs):print('Feasible ensemble bank',f.result(),flush=True)

def simplex(gram,prior,reg):
    # E is the net loss of each complete, same-leg portfolio. Barycentric holdings give exactly E @ w.
    k=len(prior);P=np.eye(k)-np.ones((k,k))/k
    g=P@gram@P;lin=P@gram@np.ones(k)/k
    unit=max(.02,float(np.trace(g)/k))
    H=g+reg*unit*np.eye(k);f=lin-reg*unit*prior
    scale=max(1.e-8,np.diag(H).max())
    H=H/scale;f=f/scale
    def fun(w):return .5*w@H@w+f@w
    res=minimize(fun,prior,jac=lambda w:H@w+f,method='SLSQP',bounds=[(0,1)]*k,
        constraints=[dict(type='eq',fun=lambda w:w.sum()-1.,jac=lambda w:np.ones(k))],
        options={'maxiter':90,'ftol':2e-9,'disp':False})
    w=res.x
    if not np.isfinite(w).all() or np.min(w)<-1e-6 or abs(w.sum()-1)>1e-6:raise FloatingPointError('Invalid simplex')
    return np.maximum(w,0)/np.maximum(w,0).sum()

STYLES={'stable':(.95,.65,500,120),'recent':(.55,.35,190,60),'tail':(.80,.05,430,95)}
def make_fit(train,config):
    reg,power,half,shrink=STYLES[config];E=train['E'];n,nj,k=E.shape
    risk=train['risk'];idx=np.unique(train['date'],return_inverse=True)[1]
    weight=np.exp(-np.log(2)*(idx.max()-idx)/half)
    # Identical hedge contracts on the same opening receive one effective observation.
    code=train['hs']+.01*train['cp'];uniq=np.column_stack((np.ones(n,bool),code[:,1]!=code[:,0],
        (code[:,2]!=code[:,0])&(code[:,2]!=code[:,1])))
    router=train['physical'];direction=np.arange(3)[None,:]==router[:,None]
    imp=.7*direction+.3*uniq/uniq.sum(1)[:,None]
    wt=weight[:,None]*imp*(75/np.maximum(15,risk[:,None]))**(2*power)
    flat=E.reshape(-1,k).astype(float);w=wt.ravel()
    pivot=np.zeros(k);pivot[0]=.45;pivot[1]=.1;pivot[3]=.15;pivot[4]=.15;pivot[5]=.15
    gram=(flat.T*w)@flat/max(w.sum(),1e-8)
    base=simplex(gram,pivot,reg)
    gr=train['groups'].reshape(-1,train['groups'].shape[2])
    sizes=(1,4,8,8,12,12,6,8,8)
    look=[];acc=np.tile(base,(len(gr),1));weightn=np.ones(len(gr))
    for col,ng in enumerate(sizes):
        L=np.tile(base,(ng,1));alpha=np.zeros(ng,dtype=float)
        if col:
            for b in range(ng):
                pos=(gr[:,col]==b)&(w>0)
                if pos.sum()<12:continue
                local=flat[pos];lw=w[pos];N=lw.sum()
                cov=(local.T*lw)@local/max(N,1e-8)
                # Shrink by distinct sessions as well as total sample weight.
                n_dates=len(np.unique(np.repeat(idx,3)[pos]))
                mix=N/(N+4*shrink);confidence=n_dates/(n_dates+shrink)
                L[b]=simplex(mix*cov+(1-mix)*gram,base,reg*1.4)
                alpha[b]=confidence
            b=gr[:,col];acc+=alpha[b,None]*L[b];weightn+=alpha[b]
        look.append((L,alpha))
    wloc=acc/weightn[:,None]
    ylocal=(flat*wloc).sum(1).reshape(n,3)
    # Regress paired loss differences against the native physical router. Winsorisation affects fit only.
    X=train['Z'].astype(float)
    X=X-X[np.arange(n),router,None,:]
    rs=np.maximum(20,risk)[:,None];base2=ylocal[np.arange(n),router,None]**2
    y=((ylocal**2-base2)/rs**2).clip(-6,6)
    sw=np.repeat(weight,3);A=X.reshape(-1,X.shape[-1]);b=y.ravel()
    cov=(A.T*sw)@A
    lam=.6*np.maximum(np.diag(cov),weight.sum()*.02)
    beta=np.linalg.solve(cov+np.diag(lam),(A.T*sw)@b)
    return {'base':base,'look':look,'routing':beta}

def weight_array(desc,meta,local):
    n=len(desc['date']);k=len(meta['base'])
    W=np.broadcast_to(meta['base'],(n,3,k)).copy()
    if not local:return W
    scale=np.ones((n,3))
    for i,(vals,alpha) in enumerate(meta['look'][1:],1):
        g=desc['groups'][:,:,i]
        W+=alpha[g,None]*vals[g];scale+=alpha[g]
    return W/scale[:,:,None]

def router(desc,meta,kind):
    j=desc['physical'];r=np.arange(len(j))
    if kind=='physical':return j
    if kind=='spread':return np.full(len(j),2,'i1')
    pre=desc['Z']@meta['routing']
    pre=pre-pre[r,j,None]
    p=desc['legacy_score'];q=desc['qscore']
    pp=(p-p[r,j,None]).clip(-2,2);qq=(q-q[r,j,None]).clip(-2,2)
    score=pre+(.15 if kind=='adaptive' else .8)*pp+.08*qq+.008*(np.arange(3)[None,:]!=j[:,None])
    return score.argmin(1)
def save_meta(path,meta):
    data={'base':meta['base'],'routing':meta['routing']}
    for i,(v,a) in enumerate(meta['look']):data[f'L{i}']=v;data[f'A{i}']=a
    np.savez_compressed(path,**data)
def load_meta(path):
    with np.load(path,allow_pickle=False) as z:
        return {'base':z['base'],'routing':z['routing'],'look':[(z[f'L{i}'],z[f'A{i}']) for i in range(9)]}

def fit_year(job):
    bank,out,year,h=job
    sources=sorted(Path(bank).glob(f'??????_{h}.npz'))
    records={int(f.stem[:6]):dict(np.load(f,allow_pickle=False)) for f in sources if year-4<=int(f.stem[:4])<=year}
    daily=[];dates=[];exits=[];counts=[]
    for mo in (1,4,7,10):
        q=year*100+mo;test=records.get(q)
        if test is None:continue
        history=[v for key,v in records.items() if month_shift(q,-42)<=key<q]
        data={k:np.concatenate([v[k] for v in history]) for k in test}
        data=subset(data,data['exit']<q*100+1)
        if not len(data['date']) or data['exit'].max()>=q*100+1:raise ValueError('Meta training purge')
        # Stratification-independent deterministic cap, preserving original dates for time weights.
        if len(data['date'])>18000:
            ix=np.sort(np.random.default_rng(61944).choice(len(data['date']),18000,replace=False));data=subset(data,ix)
        dt,g,n=np.unique(test['date'],return_inverse=True,return_counts=True)
        ex=np.zeros(len(dt),int);np.maximum.at(ex,g,test['exit'])
        keys=[];sums=[];r=np.arange(len(g))
        for style in STYLES:
            meta=make_fit(data,style);save_meta(out/f'meta_{q}_{h}_{style}.npz',meta)
            for local in (0,1):
                w=weight_array(test,meta,local)
                e=(test['E']*w).sum(-1)
                for route in ('physical','spread','adaptive','guarded'):
                    j=router(test,meta,route);keys.append(f'ensemble/{style}/{local}/{route}')
                    sums.append(np.bincount(g,weights=e[r,j]**2))
        daily.append(np.column_stack(sums));dates.append(dt);counts.append(n);exits.append(ex)
    np.savez_compressed(out/f'ens_{year}_{h}.npz',names=np.array(keys),date=np.concatenate(dates),exit=np.concatenate(exits),n=np.concatenate(counts),sse=np.vstack(daily))
    return year,h
def run_meta(bank,out,jobs,first=2014,last=2026):
    out=Path(out);out.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(jobs) as pool:
        fs=[pool.submit(fit_year,(bank,out,y,h)) for y in range(first,last+1) for h in (1,2) if not (out/f'ens_{y}_{h}.npz').exists()]
        for f in as_completed(fs):print('Rolling ensemble',f.result(),flush=True)
