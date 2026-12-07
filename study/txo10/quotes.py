"""Historical nonreserved liquidation examples and per-contract opening snapshots."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from datetime import date
from collections import defaultdict
import numpy as np
from scipy.special import ndtr
from sabrcurve.confirm_data import months,plus_month,futures_info
from sabrcurve.durable_flow import monthly_flow
from sabrcurve.history import calendar_expiry
from sabrcurve.market import reserved

MAX_MONEY=.15
EMPTY = np.empty((0,9))
def days_back(m):
    y,mo=int(m[:4]),int(m[4:])
    return f'{y-1}12' if mo==1 else f'{y}{mo-1:02d}'

def price(f,k,t,v,cp):
    st=np.maximum(1.e-8,v*np.sqrt(np.maximum(1.e-10,t)))
    d1=np.log(f/k)/st+.5*st
    return np.maximum(0.,cp*(f*ndtr(cp*d1)-k*ndtr(cp*(d1-st))))

def implied(k,t,p,cp):
    lo=np.full(len(p),.012);hi=np.full(len(p),2.)
    for _ in range(13):
        mid=.5*(lo+hi)
        below=price(1.,k,t,mid,cp)<p
        lo=np.where(below,mid,lo);hi=np.where(below,hi,mid)
    return .5*(lo+hi)

def get_series(book,day,front):
    """The forward, ATM estimate and peer book are computed from nonreserved strikes."""
    bins=defaultdict(list)
    for (ser,k,c),b in book.items():
        if np.isfinite(k) and k>0 and abs(np.log(k/front))<=.19 and np.isfinite(b[8]) and b[8]>0:
            bins[ser].append((k,c,*b))
    out={}
    dt=date.fromisoformat(day)
    for ser,rows in bins.items():
        if not ser[:6].isdigit():continue
        try:t=(calendar_expiry(ser)-dt).days
        except (ValueError,IndexError,KeyError):continue
        if not 1<=t<=50 or len(rows)<3:continue
        a=np.array(rows);k,cp=a[:,:2].T;b=a[:,2:]
        non=np.array([not reserved(v) for v in k])
        paired={v:s for v,s in zip(k[non&(cp<0)],b[non&(cp<0),8])}
        parity=sorted((abs(s-paired[v]),v+s-paired[v]) for v,s in zip(k[non&(cp>0)],b[non&(cp>0),8]) if v in paired)
        f=np.median([v for _,v in parity[:9]]) if len(parity)>=5 else front
        if not np.isfinite(f) or not .85<f/front<1.15:f=front
        keep=np.abs(np.log(k/f))<MAX_MONEY
        k,cp,b,non=k[keep],cp[keep],b[keep],non[keep]
        if len(k)==0:continue
        tim=t/365.;iv=implied(k/f,tim,b[:,8]/f,cp)
        m=np.log(k/f);otm=(cp*m>=-.0001)&non&(iv>.025)&(iv<1.6)
        ix=np.flatnonzero(otm)
        atm=np.median(iv[ix[np.argsort(abs(m[ix]))[:8]]]) if len(ix) else .22
        atm=np.clip(atm,.045,1.20);out[ser]=(k,cp,b,non,f,t,iv,atm)
    return out

def book_states(k,cp,b,non,ser,f,t,iv,atm,hist,day_no):
    """Current market data plus lagged peer liquidity. Held strikes never enter peer or lag pools."""
    norm=10000/f
    mark=b[:,8]*norm;bid=b[:,6]*norm;ask=b[:,7]*norm
    okb=(bid>0)&(np.isnan(ask)|(ask>=bid));oka=(ask>0)&(np.isnan(bid)|(ask>=bid))
    ask_gap=np.where(oka,ask-mark,np.nan);bid_gap=np.where(okb,mark-bid,np.nan)
    m=np.log(k/f);vscale=max(12.,atm*10000/np.sqrt(252))
    tau=t/365.
    st=iv*np.sqrt(tau);d1=-m/np.maximum(.003,st)+.5*st
    delta=ndtr(d1)-(cp<0)
    common=[m,cp,np.full(len(k),t),iv,np.full(len(k),atm),delta,mark,ask_gap,bid_gap,
        np.log1p(np.maximum(0,np.nan_to_num(b[:,4]))),np.log1p(np.maximum(0,np.nan_to_num(b[:,5]))),
        np.full(len(k),len(ser)>6),np.full(len(k),vscale),np.full(len(k),f),np.full(len(k),date.fromisoformat(day_no).weekday())]
    # Current peer costs, historical peer costs and historically unreliable quotes after moneyness shifts.
    peer=np.zeros((len(k),12),'f4');own=np.zeros((len(k),5),'f4')
    for side in (-1,1):
        ix=np.flatnonzero(cp==side);pool=np.flatnonzero((cp==side)&non)
        if not len(ix) or not len(pool):continue
        order=np.argsort(k[pool]);pool=pool[order]
        past=np.array([hist.get((ser,float(k[i]),int(side)),np.zeros(5)) for i in pool])
        # Past observations at the reserved strike are never stored; use the leave-one-strike-out peer surface for it.
        ownpool={k[idx]:p for idx,p in zip(pool,past)}
        for idx in ix:own[idx]=ownpool.get(k[idx],np.zeros(5))
        for s,sh in enumerate((-.012,0,.012)):
            query=k[ix]*np.exp(-sh*atm/.20)
            at=np.searchsorted(k[pool],query)
            loc=np.clip(at[:,None]+np.arange(-4,5),0,len(pool)-1);pick=pool[loc]
            unique=np.ones_like(loc,bool);unique[:,1:]=loc[:,1:]!=loc[:,:-1];unique&=k[pick]!=k[ix,None]
            w=unique/(1+(np.abs(k[pick]-query[:,None])/max(25.,f*.002))**2)
            for kk,z in enumerate((ask_gap[pick],bid_gap[pick],past[loc,0],past[loc,1])):
                valid=np.isfinite(z);wt=w*valid
                peer[ix,4*s+kk]=np.sum(wt*np.clip(np.nan_to_num(z),-500,1000),axis=1)/np.maximum(wt.sum(1),1e-10)
    # Common structure for nonreserved training legs and held targets. Exact own historical features are
    # kept apart, only used on the nonreserved hedge or when learning its ask.
    x=np.column_stack((*common,peer,own)).astype('f4')
    return x,ask_gap,bid_gap,non

def build_month(job):
    cache,dest,month,terminal=job
    prev=days_back(month);nxt=plus_month(month)
    mm=[m for m in (prev,month,nxt) if m>='200601' and m<=terminal]
    books={};markets=futures_info(cache,mm)
    for m in mm:books.update(monthly_flow(cache,m))
    days=sorted(k for k in markets if k in books)
    hist={};records=defaultdict(list);training={1:defaultdict(list),2:defaultdict(list)}
    for seq,day in enumerate(days):
        if day[:6]>month:break
        front=markets[day][1][3]
        if not np.isfinite(front) or front<=0:continue
        sub=get_series(books[day],day,front)
        for ser,(k,cp,bar,non,f,t,iv,atm) in sub.items():
            if day[:6]==month:
                x,ag,bg,_=book_states(k,cp,bar,non,ser,f,t,iv,atm,hist,day)
                start=records.get('_count',0)
                for key,arr in [('day',np.full(len(k),int(day),'i4')),('ser',np.full(len(k),ser)),('k',k.astype('i4')),('cp',cp.astype('i1')),('x',x)]:
                    records[key].append(arr)
                records['_count']=start+len(k)
                for h in (1,2):
                    if seq+h>=len(days):continue
                    end=days[seq+h];horizon=(date.fromisoformat(end)-date.fromisoformat(day)).days
                    if markets[day][0]!=markets[end][0] or t<=horizon:continue
                    closef=markets[end][1][3]
                    if not np.isfinite(closef) or closef<=0:continue
                    ret=np.log(closef/front);book=books[end]
                    idx=np.flatnonzero(non)
                    future=np.array([book.get((ser,k[i],int(cp[i])),(np.nan,)*9)[6:9] for i in idx]).reshape(-1,3)
                    eb,ea,em=future.T
                    valid=(np.isfinite(em)&(em>0)&((eb>0)|(ea>0))&(~np.isfinite(ea+eb)|(ea>=eb)))
                    idx=idx[valid];eb,ea,em=eb[valid],ea[valid],em[valid]
                    if not len(idx):continue
                    mark0=bar[idx,8]
                    f1=f*np.exp(ret);reprice=(price(f1,k[idx],np.maximum(t-horizon,0)/365.,iv[idx],cp[idx])-price(f,k[idx],t/365.,iv[idx],cp[idx]))
                    scale=max(12,1e4*atm*np.sqrt(h/252.))
                    base=mark0+reprice
                    y=np.column_stack(((em-base)*10000/f,np.where(eb>0,em-eb,np.nan)*10000/f,np.where(ea>0,ea-em,np.nan)*10000/f))/scale
                    for key,val in [('idx',(start+idx).astype('i4')),('exit',np.full(len(idx),int(end),'i4')),
                                    ('ret',np.full(len(idx),ret,'f4')),('y',y.astype('f4'))]:
                        training[h][key].append(val)
            else:
                ag=(bar[:,7]-bar[:,8])*10000/f;bg=(bar[:,8]-bar[:,6])*10000/f
                ag=np.where(bar[:,7]>0,ag,np.nan);bg=np.where(bar[:,6]>0,bg,np.nan)
            for i in np.flatnonzero(non):
                key=(ser,float(k[i]),int(cp[i]))
                last=hist.get(key)
                v=np.array([np.clip(np.nan_to_num(ag[i]),-400.,1000.),np.clip(np.nan_to_num(bg[i]),-400,1000.),
                            float(np.isfinite(ag[i])),float(np.isfinite(bg[i])),float(np.isfinite(ag[i]) and ag[i]>25)])
                hist[key]=v if last is None else .7*last+.3*v
    payload={k:np.concatenate(v) for k,v in records.items() if k!='_count'}
    for h,rows in training.items():payload.update({f'{h}_{k}':np.concatenate(v) for k,v in rows.items() if v})
    tmp=dest/(month+'.tmp.npz');np.savez_compressed(tmp,**payload);tmp.replace(dest/(month+'.npz'))
    return month

def build(cache,out,jobs,start='200601',end='202612'):
    dest=Path(out);dest.mkdir(exist_ok=True,parents=True)
    args=[(Path(cache),dest,m,end) for m in months(start,end) if not (dest/(m+'.npz')).exists()]
    with ProcessPoolExecutor(jobs) as pool:
        fs=[pool.submit(build_month,a) for a in args]
        for i,job in enumerate(as_completed(fs),1):
            m=job.result()
            if i%24==0 or i==len(fs):print('Nonreserved quote tapes',i,len(fs),m,flush=True)
