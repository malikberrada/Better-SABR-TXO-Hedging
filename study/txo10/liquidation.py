"""Predict executable terminal quotes under opening-time index shock scenarios."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import json
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from .quotes import price

QUANTILES=np.array([.004,.025,.075,.17,.32,.50,.68,.83,.925,.975,.996])
WEIGHTS=np.diff(np.r_[0.,.5*(QUANTILES[1:]+QUANTILES[:-1]),1.])
def clean(x):return np.nan_to_num(x,nan=0.,posinf=30.,neginf=-30.)

class Market:
    def __init__(self,path):
        with np.load(path,allow_pickle=False) as z:
            self.d=z['date'];self.x=z['X'];self.m=z['mkt'];self.y=z['y'];self.end=z['exit']
        self.s=np.maximum(.003,.45*self.m[:,10]+.35*self.m[:,11]+.20*self.m[:,12])
    def macro(self,days):
        i=np.searchsorted(self.d,days);np.testing.assert_array_equal(self.d[i],days)
        m=self.m[i];s=self.s[i]
        return np.nan_to_num(np.column_stack((m[:,0]/s,m[:,1]/s,m[:,3]/s,m[:,5],m[:,6:10]/s[:,None],
                  m[:,10:13]/s[:,None],m[:,13],m[:,14]/s,self.x[i,20:27],self.x[i,45:52]))).clip(-10,10).astype('f4')
    def shocks(self,dates,h):
        result=[];unique,back=np.unique(dates,return_inverse=True)
        for day in unique:
            i=np.searchsorted(self.d,day)
            avail=np.flatnonzero((self.end[:,h-1]<day)&np.isfinite(self.y[:,h-1]))[-760:]
            if len(avail)<15:
                q=np.array([-3.1,-2.,-1.45,-.95,-.47,0.,.47,.95,1.45,2.,3.1])
            else:
                y=(self.y[avail,h-1]/(self.s[avail]*np.sqrt(h))).clip(-9,9)
                # Modest regime conditioning, with most mass retained in the unconditional component.
                a=self.m[avail,0]/self.s[avail];b=self.m[i,0]/self.s[i]
                wt=np.exp(-np.log(2)*np.arange(len(y))[::-1]/410)*(.65+.35*np.exp(-.5*((a-b)/1.1)**2))
                order=np.argsort(y);prob=(np.cumsum(wt[order])-.5*wt[order])/wt.sum()
                q=np.interp(QUANTILES,prob,y[order])
                mean=np.average(y,weights=wt)
                q=q-q@WEIGHTS+np.clip(mean,-.17,.17)
                # Restore the empirical second moment diluted by finite quadrature.
                sd=np.sqrt(np.average((y-mean)**2,weights=wt));mu=q@WEIGHTS
                q=mu+(q-mu)*np.clip(sd/np.sqrt(((q-mu)**2)@WEIGHTS),.85,1.30)
            result.append(q*self.s[i]*np.sqrt(h))
        return np.array(result)[back]

def predictors(x,h,shock,market,own):
    """shock is hypothetical at inference and realized only in matured training examples."""
    t=x[:,2];cp=x[:,1];m=x[:,0]
    risk=np.maximum(12.,x[:,4]*1e4*np.sqrt(h/252));tau=np.maximum(t/365,1/365)
    w=x[:,4]*np.sqrt(tau)
    rel=shock*1e4/risk
    zn=cp*m/w;future=cp*(m-shock)/np.maximum(x[:,4]*np.sqrt(np.maximum(1,t-h)/365),.002)
    raw=np.column_stack((np.sqrt(h),np.log1p(t),x[:,11],x[:,14],x[:,4],x[:,3],x[:,3]/x[:,4],cp,
         x[:,5],zn,future,rel,rel*cp,rel**2,shock*100,cp*shock*100,x[:,6]/risk,
         np.nan_to_num(x[:,7:9])/risk[:,None],np.isnan(x[:,7:9]),x[:,9:11],x[:,15:27]/risk[:,None],market,
         np.log(np.maximum(.05,risk/80))))
    if own:raw=np.column_stack((raw,x[:,27:29]/risk[:,None],x[:,29:]))
    return clean(raw).clip(-20,20).astype('f4')

def train(tapes,market,year,seed=31719):
    pieces={'x':[],'d':[],'h':[],'r':[],'y':[]};last=0
    rng=np.random.default_rng(seed+year)
    for path in sorted(Path(tapes).glob('??????.npz')):
        if not max(2006,year-5)<=int(path.stem[:4])<year:continue
        with np.load(path,allow_pickle=False) as z:
            if 'day' not in z:continue
            for h in (1,2):
                p=f'{h}_'
                if p+'idx' not in z:continue
                mask=z[p+'exit']<year*10000+101
                ids=np.flatnonzero(mask)
                if not len(ids):continue
                # Uniform cap by month and horizon. No selection on the realized quote or move.
                if len(ids)>1100:ids=np.sort(rng.choice(ids,1100,replace=False))
                row=z[p+'idx'][ids];dates=z['day'][row]
                ks=z['k'][row]
                if np.any((ks//50)%5==2):raise ValueError('Reserved option in broad training')
                last=max(last,int(z[p+'exit'][ids].max()))
                for k,v in dict(x=z['x'][row],d=dates,h=np.full(len(row),h),r=z[p+'ret'][ids],y=z[p+'y'][ids]).items():
                    pieces[k].append(v)
    ds={k:np.concatenate(v) for k,v in pieces.items()};market_x=market.macro(ds['d'])
    ys=ds['y'];output=[]
    for side in (0,1):
        # Conditional net bid or ask departure from the constant-IV mark after the observed move.
        out=ys[:,0]-ys[:,1] if side==0 else ys[:,0]+ys[:,2]
        valid=np.isfinite(out+ys[:,0]);raw=out[valid].clip(-12,12);mark=ys[valid,0].clip(-8,8)
        y=np.column_stack((raw,raw**2,mark,mark**2))
        xx=predictors(ds['x'][valid],ds['h'][valid],ds['r'][valid],market_x[valid],side==1)
        scale=np.maximum(.08,y.std(axis=0))
        tree=ExtraTreesRegressor(n_estimators=15,max_depth=15,min_samples_leaf=36,max_features=.75,
            random_state=seed+side,n_jobs=1)
        tree.fit(xx,y/scale)
        output.append((tree,scale))
    return output,dict(year=int(year),n=len(ys),last_training_exit=last,reserved_used=False)

def reference_quotes(quote,panel,h,market,models):
    d=panel;dt=d['date'];keys={(int(a),str(s),int(k),int(c)):i for i,(a,s,k,c) in enumerate(zip(quote['day'],quote['ser'],quote['k'],quote['cp']))} if 'day' in quote else {}
    kk=d['codes'][:,:,0];cp=d['codes'][:,:,1];n=len(dt)
    arr=np.array([[keys.get((int(a),str(s),int(k),int(c)),-1) for k,c in zip(krow,crow)] for a,s,krow,crow in zip(dt,d['series'],kk,cp)])
    uniq={};sx=[];ss=[];si=[];sc=[]
    # One query per contract and opening date, plus target/hedge quote side.
    for i in range(n):
        for j in range(4):
            key=(int(dt[i]),str(d['series'][i]),int(kk[i,j]),int(cp[i,j]),int(j>0))
            if key not in uniq:
                idx=arr[i,j]
                if idx>=0:x=quote['x'][idx].copy()
                else:
                    m=np.log(kk[i,j]/d['f'][i]);atm=max(.035,d['sabr'][i,0])
                    x=np.zeros(32,'f4')
                    x[:15]=[m,cp[i,j],d['days'][i],d['iv'][i,j],atm,d['ds'][i,j],d['mark'][i,j],d['ask'][i,j]-d['mark'][i,j],
                         d['mark'][i,j]-d['bid'][i,j],np.log1p(max(0,d['vol'][i,j])),np.log1p(max(0,d['oi'][i,j])),
                         len(d['series'][i])>6,atm*10000/np.sqrt(252),d['f'][i],int(market.m[np.searchsorted(market.d,dt[i]),-1])]
                uniq[key]=len(sx);sx.append(x);ss.append(dt[i]);si.append((i,j));sc.append(j>0)
            arr[i,j]=uniq[key]
    sx=np.asarray(sx);ss=np.array(ss);hedger=np.array(sc)
    macro=market.macro(ss);sh=market.shocks(ss,h)
    scale=np.maximum(12.,sx[:,4]*1e4*np.sqrt(h/252))
    move=sh.ravel();kq=len(WEIGHTS)
    X=np.repeat(sx,kq,0);mac=np.repeat(macro,kq,0)
    mean=np.empty((len(sx),kq));sig=mean.copy();sigmark=mean.copy()
    for side in (0,1):
        sel=hedger==bool(side);rr=np.repeat(sel,kq)
        if not np.any(rr):continue
        xx=predictors(X[rr],np.full(rr.sum(),h),move[rr],mac[rr],side==1)
        tree,units=models[side]
        pred=(tree.predict(xx)*units).reshape(sel.sum(),kq,-1)
        mean[sel]=pred[:,:,0]*scale[sel,None]
        sig[sel]=np.sqrt(np.maximum(.00005,pred[:,:,1]-pred[:,:,0]**2))*scale[sel,None]
        sigmark[sel]=np.sqrt(np.maximum(.00005,pred[:,:,3]-pred[:,:,2]**2))*scale[sel,None]
    # Apply the learned executable-price residual to the actual opening IV and mark in this book.
    i0,j0=np.asarray(si).T;fk=d['f'][i0];ks=kk[i0,j0];cps=cp[i0,j0];ivs=d['iv'][i0,j0]
    t=d['days'][i0];wd=np.clip(sx[:,14],0,6);gap=h+2*((wd+h)>=5)
    t0=price(fk,ks,t/365,ivs,cps)
    t1=price(fk[:,None]*np.exp(sh),ks[:,None],np.maximum(t-gap,0)[:,None]/365,ivs[:,None],cps[:,None])
    prices=np.maximum(.02*10000/fk[:,None],d['mark'][i0,j0,None]+(t1-t0[:,None])*(10000/fk[:,None])+mean)
    scenarios=prices[arr];vol=sig[arr];mv=sigmark[arr]
    sg=d['sign'];w=WEIGHTS
    fee=.8e4/d['f']
    target=(1-.001)*scenarios[:,0]-(1+.001)*d['ask'][:,0,None]-fee[:,None]
    short=(1-.001)*d['bid'][:,1:,None]-(1+.001)*scenarios[:,1:]-fee[:,None,None]
    shock=sh[arr[:,0]]
    spread=np.where(np.isfinite(d['width'])&(d['width']>=0),d['width'],1.)*1e4/d['f']
    fee_f=spread+.3e4/d['f']+.4*d['future'][:,0]/d['f']
    future=-(d['future'][:,0]/d['f'])[:,None,None]*np.expm1(shock[:,None,:])*1e4-sg[:,:,None]*fee_f[:,None,None]
    future=np.where(sg[:,:,None]!=0,future,0.)
    T=target[:,None,:];U=future;V=short
    avg=lambda a:np.sum(a*w,axis=-1)
    optional_cov=avg(np.minimum(vol[:,:1],mv[:,:1])*np.minimum(vol[:,1:],mv[:,1:]))
    return dict(
                tt=avg(T*T),tu=avg(T*U),tv=avg(T*V),uu=avg(U*U),uv=avg(U*V),vv=avg(V*V),
                wt=avg(vol[:,:1]**2),wv=avg(vol[:,1:]**2),common=optional_cov,mt=avg(T),mu=avg(U),mv=avg(V))

def predict_year(job):
    tape,panels,index,dest,year=job;market=Market(index)
    model,audit=train(tape,market,year)
    for path in sorted(Path(panels).glob(f'{year}??.npz')):
        out={}
        with np.load(path,allow_pickle=False) as z,np.load(Path(tape)/path.name,allow_pickle=False) as zz:
            quote={k:zz[k] for k in ('day','ser','k','cp','x') if k in zz}
            for h in (1,2):
                p=f'{h}_'
                if p+'date' not in z:continue
                d={k[len(p):]:z[k] for k in z.files if k.startswith(p)}
                m=reference_quotes(quote,d,h,market,model)
                out.update({p+k:v for k,v in m.items()})
        tmp=dest/(path.stem+'.tmp.npz');np.savez_compressed(tmp,**out);tmp.replace(dest/path.name)
    (dest/f'cal_{year}.json').write_text(json.dumps(audit,indent=2)+'\n')
    return year

def run(tape,panels,index,dest,jobs,first=2011,last=2026):
    dest=Path(dest);dest.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(jobs) as pool:
        fs=[pool.submit(predict_year,(tape,panels,index,dest,y)) for y in range(first,last+1) if not (dest/f'cal_{y}.json').is_file()]
        for f in as_completed(fs):print('Liquidation forecasts',f.result(),flush=True)
