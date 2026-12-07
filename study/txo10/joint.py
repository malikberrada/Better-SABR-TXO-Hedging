"""Joint constrained futures and option correction fitted on matured nonreserved trades."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
from .liquidation import Market,clean
from txo09.scenarios import choose_hq

def repeat(x):return np.broadcast_to(x[:,None],(len(x),3))
def stack(*cols):return np.stack(cols,axis=-1).astype('f4')
def project(sign,h):return sign*np.clip(sign*h,0,3)

def design(d,market):
    r=np.maximum(15,d['risk']);sc=r[:,None];ds=repeat(d['ds'][:,0]);dh=d['ds'][:,1:]
    a=d['ask'];b=d['bid'];mk=d['mark'];sg=d['sign']
    m=market.macro(d['date'])
    tt=repeat(np.log1p(d['days'])/3.-.7);near=repeat(np.minimum(1.,8/np.maximum(1,d['days'])))
    side=repeat(d['codes'][:,0,1]);hs=d['codes'][:,1:,1];opp=(side!=hs)
    zr=np.clip(d['z'][:,1:],-4,4);zt=repeat(np.clip(d['z'][:,0],-4,4))
    cost=repeat(np.minimum(6,np.maximum(0,a[:,0]-mk[:,0])/r))
    bidloss=np.maximum(0,mk[:,0]-np.where(np.isfinite(b[:,0])&(b[:,0]>0),b[:,0],0))/r
    bidloss=repeat(np.minimum(4,bidloss))
    offer=np.clip((a[:,1:]-mk[:,1:])/sc,-2,5);rich=np.clip((b[:,1:]-mk[:,1:])/sc,-4,3)
    wid=np.clip((a[:,1:]-b[:,1:])/sc,0,6)
    lag=np.clip(np.expm1(np.minimum(8,d['lag'][:,:,2]))/sc,0,4)
    time=(tt+.7)
    bank_h=d['bh'].mean(-1);bank_q=d['bq'].mean(-1)
    # Preserve each constituent exposure on the same physical instrument before averaging.
    reg=repeat(np.log(np.maximum(.1,d['risk']/np.sqrt(d['horizon'])/85)).clip(-2,2))
    move,overn,tr5,tr20,curve=[repeat(m[:,i]) for i in (0,2,4,5,12)]
    drift=repeat(np.clip(m[:,7]*np.sqrt(120),-2,2))
    hist=d['phys']
    z1=repeat(np.ones(len(r)));same=hs*side
    base_col=stack(z1,side,hs,same,zt,zr,tt,near,reg,ds,dh,bank_q-.7,bank_h,
          opp*zt,opp*zr,near*zt,bidloss,bidloss*side,offer,rich,wid*hs,
          np.clip(d['iv'][:,1:]/d['sabr'][:,0,None]-1,-2,2),
          (hist[:,:,3]-bank_h),hist[:,:,4]-bank_q,hist[:,:,6]-ds,hist[:,:,7]-dh,
          (hist[:,:,8]-ds),hist[:,:,9]-dh,np.clip(np.log1p(np.maximum(0,d['vol'][:,1:]))/4-1,-1,1),
          lag,offer*dh,rich*dh,bidloss*ds,repeat(np.maximum(d['sabr'][:,2],0).clip(0,3))-.5,
          move,overn,tr5,tr20,drift,curve,reg*side)
    slope=stack(z1,side,hs,zt,zr,near,reg,ds,dh,bank_q-.7,rich,offer,bidloss,
                move,overn,tr5,tr20,drift,curve,repeat(m[:,14]),repeat(m[:,17]),repeat(m[:,21]))
    base_col=np.nan_to_num(base_col).clip(-6,6)
    slope=np.nan_to_num(slope).clip(-5,5)
    # Three opening-time anchors on each separately tradable leg.
    anchor_h=np.stack((bank_h, .5*bank_h+.5*hist[:,:,0],project(sg,ds-dh*hist[:,:,4])),axis=-1)
    anchor_q=np.stack((bank_q, .5*bank_q+.5*hist[:,:,1],hist[:,:,4]),axis=-1)
    legacy_h=bank_h.copy();legacy_q=bank_q.copy()
    legacy_h[:,2]=d['baseh'];legacy_q[:,2]=d['baseq']
    return dict(X=base_col,S=slope,rate=cost.astype('f4'),ah=anchor_h,aq=anchor_q,dh=dh,
         legacy_h=legacy_h,legacy_q=legacy_q,physical=d['physical'],canonical=d['canonical'],
         phys_risk=hist[:,:,2],phys_b_risk=hist[:,:,5],risk=r,sg=sg,date=d['date'],
         held=d['held'],exit=d['exit'],horizon=d['horizon'],cash=d['cash'],
         spread=wid,hedge_strike=d['codes'][:,1:,0],hedge_side=hs,
         strike=d['codes'][:,0,0],side=d['codes'][:,0,1],series=d['series'],penalty=lag)

def make_states(panels,index,out):
    out=Path(out);out.mkdir(exist_ok=True,parents=True);market=Market(index)
    for path in sorted(Path(panels).glob('??????.npz')):
        if (out/path.name).exists():continue
        contents={}
        with np.load(path,allow_pickle=False) as z:
            for h in (1,2):
                p=f'{h}_'
                if p+'date' not in z:continue
                d={k[len(p):]:z[k] for k in z.files if k.startswith(p)}
                st=design(d,market);contents.update({p+k:v for k,v in st.items()})
        tmp=out/(path.stem+'.tmp.npz');np.savez_compressed(tmp,**contents);tmp.replace(out/path.name)
    print('Joint hedge design complete',flush=True)

def concatenate(parts):
    return {k:np.concatenate([d[k] for d in parts]) for k in parts[0]} if parts else {}

def read_block(directory,lo,hi,h,subset,cutoff=None):
    parts=[]
    for path in sorted(Path(directory).glob('??????.npz')):
        if not lo<=int(path.stem)<hi:continue
        with np.load(path,allow_pickle=False) as z:
            p=f'{h}_'
            if p+'held' not in z:continue
            held=z[p+'held'];sel=~held if subset=='dev' else held
            if cutoff is not None:sel=sel&(z[p+'exit']<cutoff)
            if np.any(sel):parts.append({k[len(p):]:z[k][sel] for k in z.files if k.startswith(p)})
    return concatenate(parts)

def month_shift(month,how):
    yr,m=divmod((month//100)*12+(month%100)-1+how,12)
    return yr*100+m+1

def loss(d,h,q,leg):
    c=d['cash'][np.arange(len(leg)),leg]
    return c[:,0]+c[:,1]*h+c[:,2]*q

def signed_features(d):
    return np.concatenate((d['X'],d['rate'][:,:,None]*d['S']),axis=-1)

def training_rows(d,mode,anchor):
    # One copy per distinct physically tradable hedge on an opening target.
    leg=np.tile(np.arange(3),(len(d['date']),1))
    keys=d['hedge_strike']+d['hedge_side']*.01
    unique=np.column_stack((np.ones(len(keys),bool),keys[:,1]!=keys[:,0],
                             (keys[:,2]!=keys[:,0])&(keys[:,2]!=keys[:,1])))
    if mode=='physical':use=(leg==d['physical'][:,None])
    else:use=unique
    i,j=np.where(use)
    if mode!='physical':
        dw=1./unique.sum(1)[i]
    else:dw=np.ones(len(i))
    return i,j,dw

# The direct fit uses the same objective on both horizons with distinct matured samples.
SPECS={
 'balanced':(.30,.55,.5,480,'all',0),
 'responsive':(.14,.30,.35,220,'all',0),
 'slow':(.65,.80,.8,900,'all',0),
 'unscaled':(.45,.0,.65,550,'all',0),
 'local':(.30,.55,.65,500,'physical',0),
 'nocostslope':(.30,.55,0.,480,'all',0),
 'physical':(.35,.55,.50,520,'all',1)}
def fit(d,spec):
    ridge,power,augment,half,mode,anchor=spec
    if d['held'].any():raise ValueError('Reserved strike in joint fit')
    i,j,weights=training_rows(d,mode,anchor)
    # A fixed subsample controls fit time without favouring realized returns.
    if len(i)>32000:
        take=np.sort(np.random.default_rng(61433).choice(len(i),32000,replace=False))
        i,j,weights=i[take],j[take],weights[take]
    X=d['X'][i,j].astype(float);S=d['S'][i,j].astype(float)
    Z=np.column_stack((X,d['rate'][i,j,None]*S))
    n0=X.shape[1];nc=Z.shape[1]
    target,u,v=d['cash'][i,j].T
    scale=d['risk'][i]
    age=np.unique(d['date'],return_inverse=True)[1][i]
    sw=(75/scale).clip(.15,4.0)**power*np.sqrt(weights*np.exp(-np.log(2)*(age.max()-age)/half))
    ah=d['ah'][i,j,anchor];aq=d['aq'][i,j,anchor];sg=d['sg'][i,j];dh=d['dh'][i,j]
    theta=np.zeros(2*nc)
    # The slope term pools sensitivity to an entry debit across real historical paths.
    # It is the least-squares derivative of the hedge response to an additive premium.
    for it in range(2):
        bh,bq=theta[:nc],theta[nc:]
        qr=aq+Z@bq;q=np.clip(qr,0,2)
        hr=ah+Z@bh-dh*(q-aq);h=project(sg,hr)
        lq=((qr>=-.02)&(qr<=2.02));lh=(sg!=0)&(sg*hr>=-.02)&(sg*hr<=3.02)
        U=u*lh;V=(v-u*lh*dh)*lq
        rawloss=target+u*h+v*q
        B=np.column_stack((Z*(sw*U)[:,None],Z*(sw*V)[:,None]))
        gram=B.T@B;rhs=-(B.T@(sw*rawloss))
        if augment:
            A=np.column_stack((S*(sw*U)[:,None],S*(sw*V)[:,None]))
            ix=np.r_[np.arange(n0,nc),np.arange(nc+n0,2*nc)]
            g=augment*(A.T@A);gram[np.ix_(ix,ix)]+=g
            rhs[ix]+=augment*(A.T@(sw*(1.001*scale)))-g@theta[ix]
        lam=ridge*np.maximum(np.diag(gram),len(i)*6.)
        rhs-=lam*theta
        step=np.linalg.solve(gram+np.diag(lam),rhs)
        theta=theta+(.8 if it==0 else .65)*step
    return theta,anchor

def positions(d,fit):
    theta,ix=fit;feat=signed_features(d);k=feat.shape[-1]
    ah=d['ah'][:,:,ix];aq=d['aq'][:,:,ix]
    q=np.clip(aq+feat@theta[k:],0,2);h=project(d['sg'],ah+feat@theta[:k]-d['dh']*(q-aq))
    return h,q

def quad(d,m,shrink,noise,corr=.55):
    # Conditional executable-price uncertainty enters both option variance and common smile moves.
    ah=d['ah'][:,:,0];aq=d['aq'][:,:,0];ds=d['X'][:,:,9]
    s={'tt':m['tt']+noise*m['wt'],'uu':m['uu'],'uv':m['uv'],'vv':m['vv']+noise*m['wv'],
       'tu':m['tu'],'tv':m['tv']-noise*corr*m['common']}
    proxy={'risk':d['risk'],'sign':d['sg'],'ds':np.column_stack((ds[:,0],d['dh']))}
    hh,qq,_=choose_hq(proxy,s,ah,aq,shrink,False)
    risk=s['tt']+hh*hh*s['uu']+qq*qq*s['vv']+2*(hh*s['tu']+qq*s['tv']+hh*qq*s['uv'])
    return hh,qq,np.maximum(0.,risk)

def choose(d,h,q,route,learned_risk=None):
    r=np.arange(len(d['date']));j=d['physical'].copy()
    if route=='spread':j=np.full(len(r),2,dtype=int)
    elif route=='canonical':j=d['canonical']
    elif route in ('quotes','hybrid'):
        if learned_risk is None:raise ValueError('Conditional quote risk is required')
        # Use a difference so the known target purchase cost, common to all legs, cancels.
        diff=learned_risk-learned_risk.min(1,keepdims=True)
        bb=d['phys_risk']**2
        cost=diff+(.25 if route=='quotes' else 2.)*(bb-bb.min(1,keepdims=True))
        cost+=.008*d['risk'][:,None]**2*(np.arange(3)[None,:]!=j[:,None])
        j=np.argmin(cost,axis=1)
    return h[r,j],q[r,j],j
