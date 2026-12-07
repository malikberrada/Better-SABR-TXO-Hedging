"""Forecast exit bid/ask costs at displaced strikes from the nonreserved closing book."""
from pathlib import Path
from datetime import datetime,timedelta
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
from scipy.special import ndtr
from sabrcurve.confirm_data import futures_info,months
from sabrcurve.durable_flow import monthly_flow
from sabrcurve.market import reserved
from better_sabr_txo.data import take,common,orientation
from sabrcurve.exec_model import cash

NODES=np.array([-4.,-2.4,-1.45,-.75,-.30,0.,.30,.75,1.45,2.4,4.])
WEIGHTS=np.array([.006,.025,.096,.14,.16,.146,.16,.14,.096,.025,.006])
WEIGHTS/=WEIGHTS.sum()
def finite(a):
    return np.nan_to_num(a,nan=0.,posinf=0.,neginf=0.)

def daily_futures(cache,mm):
    book=futures_info(cache,mm)
    prev=None; rets=[]; info={}
    for day,(symbol,reg,night,other) in sorted(book.items()):
        op,hi,lo,close,vol,settle=reg
        on,nh,nl,nc,_,_=night if night is not None else (np.nan,)*6
        mid=close if np.isfinite(close) and close>0 else settle
        if not np.isfinite(mid) or mid<=0:continue
        prevmid=prev[1] if prev and prev[0]==symbol else op
        ret=np.log(mid/prevmid) if np.isfinite(prevmid) and prevmid>0 else 0.
        rets.append(ret)
        r=np.array(rets)
        tr=lambda n: np.mean(r[-n:])
        sd=lambda n: max(.0025,np.sqrt(np.mean(r[-n:]**2)))
        info[day]=finite(np.array([ret,np.log(mid/op) if op>0 else 0.,
            np.log(op/prevmid) if op>0 and prevmid>0 else 0.,
            np.log(nc/on) if nc>0 and on>0 else 0.,np.log(nh/nl) if nh>0 and nl>0 else 0.,
            (mid-(hi+lo)/2)/max(1.,hi-lo) if np.isfinite(hi+lo) else 0.,
            tr(5),tr(20),tr(63),tr(252),sd(5),sd(20),sd(63),tr(252)/sd(252),
            (other-mid)/mid,datetime.strptime(day,'%Y%m%d').weekday()]))
        prev=(symbol,mid)
    return info

def black(f,k,t,vol,side):
    s=np.maximum(1.e-8,vol*np.sqrt(np.maximum(0.,t)))
    z=np.log(f/k)/s+.5*s
    return side*(f*ndtr(side*z)-k*ndtr(side*(z-s)))

def query_curve(pool, strikes, query, forward):
    """Local quote departures and dispersion at scenario strikes; leave the leg itself out."""
    k,settle,bid,ask=pool
    n,m=query.shape
    ans=np.zeros((n,m,4))
    if not len(k):return ans
    # Query the closest peers on both sides independently for executable closing sides.
    for side,quote in enumerate((bid,ask)):
        valid=np.isfinite(quote)&(quote>0)
        other=ask if side==0 else bid
        valid &= ~np.isfinite(other)|(bid<=ask)
        if not np.any(valid):continue
        kk=k[valid];order=np.argsort(kk);kk=kk[order]
        cost=((settle[valid]-quote[valid]) if side==0 else (quote[valid]-settle[valid]))[order]*1e4/forward
        at=np.searchsorted(kk,query)
        ids=np.clip(at[:,:,None]+np.arange(-3,4),0,len(kk)-1)
        # Remove repeated end points and the leg's own quote from its peer estimate.
        keep=np.ones_like(ids,bool);keep[:,:,1:]=ids[:,:,1:]!=ids[:,:,:-1]
        keep &= ~np.isclose(kk[ids],strikes[:,None,None])
        wid=np.maximum(30.,.0015*forward)
        w=keep/(1.+(np.abs(kk[ids]-query[:,:,None])/wid)**2)
        den=w.sum(axis=2)
        cc=np.clip(cost[ids],-2000.,2000.)
        mu=(w*cc).sum(axis=2)/np.maximum(den,1.e-12)
        dev=(w*(cc-mu[:,:,None])**2).sum(axis=2)/np.maximum(den,1.e-12)
        ans[:,:,side*2]=mu
        ans[:,:,side*2+1]=np.sqrt(np.maximum(dev,0))
    return ans

def make_features(d,book,market_info,hor):
    n=len(d['date']); sg=np.stack([orientation(d,j)[0] for j in range(3)],axis=1)
    ratio=np.stack([orientation(d,j)[1] for j in range(3)],axis=1)
    cs=np.stack([cash(d,j,sg[:,j])[0] for j in range(3)],axis=1)
    K=np.column_stack((d['strike'],d['h_strike'])); cp=np.column_stack((d['side'],d['h_side']))
    f=d['forward']; vol=d['atm']; risk=np.maximum(12.,vol*1e4*np.sqrt(hor/252))
    scale=f*1e-4*risk
    info=np.array([market_info[k] for k in d['date']])
    wd=info[:,-1].astype(int)
    days_gap=hor+2*(wd+hor>=5)
    T=d['days']/365
    rr=NODES[None,:]*risk[:,None]*1e-4
    price_scale=f*1e-4
    expected_curve=np.empty((n,4,len(NODES),4),dtype='f4')
    specifics=np.zeros((n,4,4),dtype='f4')
    keys=np.char.add(np.char.add(d['date'],'/'),d['series'])
    # The options book includes ITM as well as OTM peers on the same series.
    for key in np.unique(keys):
        ix=np.where(keys==key)[0];day,ser=key.split('/')
        bars=book.get(day,{})
        by={1:[], -1:[]}
        for (s,k,c),bar in bars.items():
            if s!=ser or reserved(k) or not np.isfinite(bar[8]) or bar[8]<0 or abs(np.log(k/f[ix[0]]))>.22:continue
            by[c].append([k,bar[8],bar[6],bar[7]])
        for side in (-1,1):
            pool=np.asarray(by[side],float).reshape(-1,4).T
            allrow,allleg=np.where(cp[ix]==side);ii=ix[allrow]
            if not len(ii):continue
            # Identical hedge strikes are queried just once for this series, side and date.
            unique,inv=np.unique(K[ii,allleg],return_inverse=True)
            q=unique[:,None]*np.exp(-rr[ix[0]][None,:])
            values=query_curve(pool,unique,q,f[ix[0]])[inv]
            expected_curve[ii,allleg]=values
            # Opposite-type bid and ask convert to a synthetic same-strike quote at opening.
            for idx,j in zip(ii,allleg):
                bar=bars.get((ser,K[idx,j],-side))
                # A permanently reserved strike supplies no opposite-side predictor.
                if bar is None or reserved(K[idx,j]):continue
                settlement,bid,ask=bar[8],bar[6],bar[7]
                parity=side*(f[idx]-K[idx,j])
                if np.isfinite(settlement) and settlement>0:
                    specifics[idx,j,0]=(settlement+parity)/price_scale[idx]
                    specifics[idx,j,3]=1.
                if np.isfinite(bid) and bid>0:specifics[idx,j,1]=(bid+parity)/price_scale[idx]
                if np.isfinite(ask) and ask>0:specifics[idx,j,2]=(ask+parity)/price_scale[idx]
    iv=np.column_stack((d['iv'],d['h_iv']))
    delta=np.column_stack((d['delta'],d['h_delta']))
    classic=np.column_stack((d['classic'],d['h_classic']))
    z=np.column_stack((d['z'],d['h_z']))
    # Infer the local vol response from the Bartlett/classical delta difference.
    vega=np.maximum(.005,np.exp(-.5*z**2)*np.sqrt(T[:,None]/(2*np.pi)))
    leverage=np.clip((delta-classic)/vega,-6.,6.)
    normstrike=K/f[:,None]
    settle=np.column_stack((d['settle'],d['h_settle']))/price_scale[:,None]
    model=np.column_stack((d['mark'],d['h_mark']))/price_scale[:,None]
    fair=np.where(np.isfinite(settle)&(settle>0),settle,model)
    S=np.exp(rr)[:,None,:]
    vols=np.clip(iv[:,:,None]+leverage[:,:,None]*rr[:,None,:],.025,2.5)
    endT=np.maximum(0,d['days']-days_gap)/365
    prem=black(S,normstrike[:,:,None],endT[:,None,None],vols,cp[:,:,None])*10000
    orig=black(1.,normstrike,T[:,None],iv,cp)*10000
    predicted=np.maximum(np.maximum(cp[:,:,None]*(S-normstrike[:,:,None]),0)*10000,prem+(fair-orig)[:,:,None])
    b=np.column_stack((d['bid'],d['h_bid']))/price_scale[:,None]
    a=np.column_stack((d['ask'],d['h_ask']))/price_scale[:,None]
    own=np.stack((np.where(np.isfinite(b)&(b>0),fair-b,fair),a-fair),axis=-1)
    # Observable forward, market return history and book features; cash/exit stored separately.
    return dict(K=K,cp=cp,ds=delta,ratio=ratio,sign=sg,curve=expected_curve,offs=finite(own),
                mark=fair,model=model,pred=predicted.astype('f4'),bid=b,ask=a,
                mkt=info,risk=risk,z=z,iv=iv,days=d['days'],gap_known=days_gap,
                series=d['series'],date=d['date'].astype('i4'),exit=d['close_date'].astype('i4'),
                held=d['held'],cash=cs,fwd=f,tx0=d['tx0'],tx_bid=d['tx_bid0'],tx_ask=d['tx_ask0'],synthetic=specifics,
                volume=np.column_stack((d['volume'],d['h_volume'])),oi=np.column_stack((d['oi'],d['h_oi'])),
                log_skew=d['rho'],nu=d['nu'],gap=d['gap'])

def build_month(job):
    cache,panels,out,month,mi=job
    fields={}
    book=monthly_flow(cache,month)
    with np.load(panels/(month+'.npz'),allow_pickle=False) as z:
        for h in (1,2):
            p=f'{h}_'
            if p+'date' not in z:continue
            d={k[len(p):]:z[k] for k in z.files if k.startswith(p)}
            keep=common(d)
            if not keep.any():continue
            a=make_features(take(d,keep),book,mi,h)
            fields.update({p+k:v for k,v in a.items()})
    temp=out/(month+'.tmp.npz');np.savez_compressed(temp,**fields);temp.replace(out/(month+'.npz'))
    return month

def build(cache,panels,out,jobs):
    cache,panels,out=map(Path,(cache,panels,out));out.mkdir(parents=True,exist_ok=True)
    mm=months('200601','202612');mi=daily_futures(cache,mm)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        todo=[pool.submit(build_month,(cache,panels,out,m,{k:v for k,v in mi.items() if k.startswith(m)})) for m in mm if not (out/(m+'.npz')).exists()]
        for i,t in enumerate(as_completed(todo),1):
            month=t.result()
            if i%36==0 or i==len(todo): print('Quote surfaces',i,len(todo),month,flush=True)
