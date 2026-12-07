"""Market-wide, prior-close sentiment, index carry, and tradable delta-neutral option cash flows."""
from pathlib import Path
from datetime import datetime,timedelta
import json
import numpy as np
from sabrcurve.confirm_data import futures_info,months
from sabrcurve.durable_flow import monthly_flow
from sabrcurve.history import calendar_expiry
from sabrcurve.market import reserved
from .surface import daily_futures,finite
from .dataset import load_month
from better_sabr_txo.data import common,take

def public_book(book,front,day):
    dt=datetime.strptime(day,'%Y%m%d').date()
    ser={s for s,_,_ in book}
    exp={s:(calendar_expiry(s)-dt).days for s in ser if s[:6].isdigit() and '/' not in s}
    vals=[]
    for (s,k,c),v in book.items():
        if reserved(k) or s not in exp or not 0<exp[s]<=48 or not np.isfinite(v[8]) or not 0<v[8] or abs(np.log(k/front))>.095:continue
        vals.append((c,c*np.log(k/front),exp[s],v[4],v[5],v[6],v[7],v[8]))
    if not vals:return np.zeros(26)
    a=np.array(vals);side,mny,days,vol,oi,bid,ask,settle=a.T
    outputs=[]
    for lo,hi,moneylo,moneyhi in [(0,16,-.002,.08),(0,46,.0,.045),(0,46,-.06,-.005)]:
        by=[]
        for c in (-1,1):
            mask=(side==c)&(days>=lo)&(days<=hi)&(mny>=moneylo)&(mny<=moneyhi)
            if not mask.any():by.append(np.zeros(5));continue
            ok1=mask&(bid>0)&(bid<=ask);ok2=mask&(ask>0)&(ask>=bid)
            w=(ask-settle)/front*1e4;wd=(settle-bid)/front*1e4
            stat=lambda x,m:float(np.median(x[m])) if np.any(m) else 0.
            by.append(np.array([np.log1p(np.nansum(vol[mask])),np.log1p(np.nansum(oi[mask])),
                               stat(np.log1p(np.maximum(0,w)),ok2),stat(np.log1p(np.maximum(0,wd)),ok1),
                               stat(np.log1p(settle/np.sqrt(np.maximum(days,1))*1e4/front),mask)]))
        diff=by[1]-by[0]
        outputs.extend(diff)
        outputs.extend((by[1][2]+by[0][2],by[1][3]+by[0][3],by[1][4]+by[0][4]))
    outputs.extend((np.mean(np.isfinite(ask)&(ask>0)),np.log1p(len(vals))))
    return np.asarray(outputs)

def month_signal(job):
    cache,out,m=job;info=futures_info(cache,[m]);books=monthly_flow(cache,m)
    rows={k:public_book(books.get(k,{}),reg[3],k) for k,(s,reg,night,n) in info.items() if np.isfinite(reg[3]) and reg[3]>0}
    (out/(m+'.json')).write_text(json.dumps({k:v.tolist() for k,v in rows.items()}))
    return m

def public_context(cache,root,jobs=5):
    from .incumbent import run_parallel
    cache,root=Path(cache),Path(root);out=root/'index_months';out.mkdir(exist_ok=True,parents=True)
    mm=months('200601','202612')
    run_parallel(month_signal,[(cache,out,m) for m in mm if not (out/(m+'.json')).exists()],jobs)
    fin=futures_info(cache,mm);mkt=daily_futures(cache,mm);dts=sorted(mkt)
    broad={}
    for f in sorted(out.glob('*.json')):broad.update(json.loads(f.read_bytes()))
    b=np.array([broad.get(k,[0.]*26) for k in dts])
    X=[];Y=[];closing=[]
    for i,k in enumerate(dts):
        m=mkt[k];sig=max(.003,.45*m[10]+.35*m[11]+.20*m[12])
        mm0=np.r_[m[:5]/sig,m[5],m[6:10]/sig,m[10:13]/sig,m[13],m[14]/sig,np.eye(5)[min(4,int(m[15]))],np.log(sig/.01)]
        # Causal breadth relative to the last twenty completed regular closes.
        center=b[max(0,i-20):i].mean(axis=0) if i else b[i]
        x=np.r_[mm0,b[i],b[i]-center];X.append(finite(x))
        now=fin[k]
        ends=[];v=[]
        for h in (1,2):
            if i+h<len(dts):
                t=dts[i+h];nxt=fin[t];ret=np.log(nxt[1][3]/now[1][3]) if nxt[0]==now[0] and nxt[1][3]>0 and now[1][3]>0 else np.nan
                ends.append(int(t));v.append(ret)
            else:ends.append(99999999);v.append(np.nan)
        closing.append(ends);Y.append(v)
    np.savez_compressed(root/'index.npz',date=np.array(dts,dtype=int),exit=np.array(closing),X=np.array(X),y=np.array(Y),mkt=np.array([mkt[k] for k in dts]))

def add_cash(job):
    root,panels,out,m=job
    results={}
    with np.load(panels/(m+'.npz')) as z:
        for h in (1,2):
            pre=f'{h}_'
            if pre+'date' not in z:continue
            d={k[len(pre):]:z[k] for k in z.files if k.startswith(pre)}; use=common(d)
            if not use.any():continue
            d=take(d,use); f=d['forward']
            a,b,u,v=[d[k] for k in ('tx_ask0','tx_bid0','tx_ask1','tx_bid1')]
            mid0=np.where(np.isfinite(a+b),.5*(a+b),np.where(np.isfinite(a),a,b))
            mid1=np.where(np.isfinite(u+v),.5*(u+v),np.where(np.isfinite(u),u,v))
            results[pre+'x']=-(mid1-mid0)*1e4/f
            results[pre+'width']=(a-b)*1e4/f
            results[pre+'entry_bid']=b;results[pre+'entry_ask']=a
    np.savez_compressed(out/(m+'.npz'),**results)
    return m

def build(cache,panels,root,jobs):
    from .incumbent import run_parallel
    root,panels=Path(root),Path(panels);out=root/'unit_cash';out.mkdir(parents=True,exist_ok=True)
    public_context(cache,root,jobs)
    run_parallel(add_cash,[(root,panels,out,m) for m in months('200601','202612') if not (out/(m+'.npz')).exists()],jobs)
