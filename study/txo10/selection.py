"""Freeze quarterly selections using only matured, nonreserved out-of-fold errors."""
from pathlib import Path
import hashlib
import json
import numpy as np
from .joint import month_shift

MODULES=('panel','quotes','liquidation','joint','candidates','stack','dev_bart','residual','selection')

def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def daily(dev,meta,res,controls,h):
    blocks=[];ids=None
    for y in range(2014,2027):
        parts=[]
        for folder,stem in ((dev,'dev'),(meta,'ens'),(res,'res')):
            with np.load(Path(folder)/f'{stem}_{y}_{h}.npz') as z:parts.append(dict(z))
        a=parts[0]
        for z in parts[1:]:
            for k in ('date','exit','n'):np.testing.assert_array_equal(a[k],z[k])
        names=np.concatenate([z['names'] for z in parts]);sse=np.column_stack([z['sse'] for z in parts])
        if ids is not None:np.testing.assert_array_equal(ids,names)
        ids=names
        if y>=2019:
            with np.load(Path(controls)/f'compare_{y}_{h}.npz') as z:
                np.testing.assert_array_equal(z['date'],a['date']);np.testing.assert_array_equal(z['n'],a['n']);comp=z['sse']
                if comp.shape[1]!=123:raise ValueError('Incomplete development controls')
        else:comp=np.full((len(a['n']),123),np.nan)
        blocks.append(dict(date=a['date'],exit=a['exit'],n=a['n'],sse=sse,comp=comp))
    return list(map(str,ids)),{k:np.concatenate([b[k] for b in blocks]) for k in blocks[0]}

def lower(m,c,seed):
    """Paired five-session circular bootstrap. A shared draw is used for all choices and controls."""
    n=len(m);size=min(5,n);rem=n%size;joined=np.column_stack((m,c));k=m.shape[1]
    cs=np.vstack((np.zeros(joined.shape[1]),np.cumsum(np.vstack((joined,joined[:size])),axis=0)))
    full=cs[size:size+n]-cs[:n];part=cs[rem:rem+n]-cs[:n] if rem else None
    rng=np.random.default_rng(seed);bs=[]
    for rep in range(6):
        ix=rng.integers(n,size=(80,(n+size-1)//size));cnt=np.zeros((80,n))
        np.add.at(cnt,(np.arange(80)[:,None],ix[:,:-1] if rem else ix),1.);tot=cnt@full
        if rem:tot+=part[ix[:,-1]]
        bs.append(100*(1-np.sqrt(tot[:,:k]/tot[:,k:].min(1)[:,None])))
    return np.quantile(np.vstack(bs),.025,axis=0)

def freeze(dev,meta,res,controls,out):
    out=Path(out);out.parent.mkdir(exist_ok=True,parents=True)
    data={};names=None
    for h in (1,2):
        ids,d=daily(dev,meta,res,controls,h)
        if names is None:names=ids
        else:assert names==ids
        proxy=[ids.index(k) for k in ('release07','bank/physical','bank/spread','physics/physical')]
        hist={}
        for y in range(2019,2027):
            for mo in (1,4,7,10):
                q=y*100+mo;available=(d['exit']<q*100+1)&(d['date']>=month_shift(q,-60)*100+1)
                exact=available&(d['date']>=20190101)
                # Change to the exact panel only after there are 350 qualifying sessions.
                select=exact if exact.sum()>=350 else available
                bench=d['comp'] if exact.sum()>=350 else d['sse'][:,proxy]
                recent=select&(d['date']>=month_shift(q,-30)*100+1)
                long_floor=lower(d['sse'][select],bench[select],73091);short_floor=lower(d['sse'][recent],bench[recent],73091)
                scores=.65*long_floor+.35*short_floor
                # Keep the strongest member of each family, then combine up to three distinct policies.
                # A single option leg will be chosen at entry by their weighted votes.
                rank=np.argsort(-scores,kind='stable');families=set();ix=[]
                for i in rank:
                    family=ids[i].split('/')[0]
                    if family in families:continue
                    if scores[i]<scores[rank[0]]-3:break
                    families.add(family);ix.append(i)
                    if len(ix)==3:break
                w=np.exp((scores[ix]-scores[ix[0]])/.75);w/=w.sum()
                hist[str(q)]=dict(names=[ids[i] for i in ix],weights=w.tolist(),lower_scores=scores[ix].tolist(),last_validation_exit=int(d['exit'][select].max()),n_dates=int(select.sum()),trades=int(d['n'][select].sum()),exact_123=bool(exact.sum()>=350),reserved_used=0)
        data[str(h)]=hist
    payload=dict(version='0.10.0',dates=[20190102,20261204],future=[20261207,20271203],thresholds=[1.,2.],governing='Each lower 2.5% percentile must exceed the threshold; 5-session paired circular bootstrap, 10000 replicates, seed 73091, strongest of 123 reselected. Bonferroni on horizons.',menu=names,quarters=data,source_hashes={k:digest(Path(__file__).parent/(k+'.py')) for k in MODULES},historical_status='Previously inspected for earlier releases; new selection uses nonreserved outcomes only.')
    raw=json.dumps(payload,sort_keys=True,indent=2,ensure_ascii=False)+'\n';out.write_text(raw,encoding='utf8');out.with_suffix('.sha256').write_text(digest(out)+'\n');return payload

def combine(d,actions,selection):
    """Vote on the physical option ID, then average only position sizes on that instrument."""
    w=np.array(selection['weights']);n=len(d['date']);r=np.arange(n);names=selection['names']
    hh,qq,jj=[np.column_stack([actions[k][i] for k in names]) for i in range(3)]
    ids=d['hedge_strike']+d['hedge_side']*.01;ids=ids[r[:,None],jj];agree=ids[:,None,:]==ids[:,:,None]
    winners=(agree*w[None,None,:]).sum(-1).argmax(1);good=agree[r,winners,:];weights=good*w[None,:];weights/=weights.sum(1)[:,None]
    return (hh*weights).sum(1),(qq*weights).sum(1),jj[r,winners]
