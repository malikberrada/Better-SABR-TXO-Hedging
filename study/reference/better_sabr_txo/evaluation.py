"""Score the frozen choices against optimized, matched Bartlett rivals."""
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import csv,gzip,json
import numpy as np
from sabrcurve.dataio import DATA
from sabrcurve.exec_run import frozen as original_frozen
from sabrcurve.exec_fit import name
from sabrcurve.floor_run import unseen_openings
from sabrcurve.quoted import option_fee
from sabrcurve.quoted_futures import tx_cashflow
from .experiment import load_arrays, train_model, save_json
from .policy import solve
from .frozen import save_forest,read_weights,predict_tree

SIG='moment/64/0.75/spread'
def fit_year(root,out,year):
    reg,audit=train_model(root,year,[64])
    out=Path(out);save_forest(out/f'weights_{year}.npz',reg[64])
    save_json(out/f'fit_{year}.json',audit)
    return year

def score_year(root,weights,out,year):
    weights=read_weights(Path(weights)/f'weights_{year}.npz')
    for hor in (1,2):
        d=load_arrays(root,year,False,hor)
        if not d['held'].all():raise ValueError('Nonreserved strike in test')
        j=2
        raw=.25*predict_tree(weights,d['X'][:,j])+.75*d['phys'][:,j]
        o={k:d[k][:,j] for k in ('ds','dh','sign','qratio','width','offset')}
        c=d['cash'][:,j]
        scores={}
        for label,canonical in [('model',False),('matched',True)]:
            h,q,_=solve(o,raw,canonical,.03)
            if np.any(np.abs(h)>3.00000001) or np.any(h*o['sign']<0) or np.any(q<0) or np.any(q>2):raise ValueError('Position bound')
            e=c[:,0]+h*c[:,1]+q*c[:,2]
            direct=(d['target_exit_bid']-d['target_ask']-option_fee(d['target_ask'],d['target_exit_bid'])+
                    q*(d['hedge_bid0'][:,j]-d['hedge_exit_ask'][:,j]-option_fee(d['hedge_bid0'][:,j],d['hedge_exit_ask'][:,j]))+
                    tx_cashflow(h,d['tx_bid0'],d['tx_ask0'],d['tx_bid1'],d['tx_ask1']))*1e4/d['forward']
            np.testing.assert_allclose(e,direct,atol=1e-9,rtol=1e-12)
            scores.update({label+'_e':e,label+'_h':h,label+'_q':q})
        # Exact after-the-fact lower attainable squared error on each box of positions.
        a=d['cash'][:,:,0];b=3*d['sign']*d['cash'][:,:,1];v=2*d['cash'][:,:,2]
        lo=a+np.minimum(0,b)+np.minimum(0,v);hi=a+np.maximum(0,b)+np.maximum(0,v)
        oracle=np.min(np.maximum(np.maximum(lo,-hi),0),axis=1)
        if np.any(oracle>np.abs(scores['model_e'])+1.e-7):raise ValueError('Oracle infeasible')
        reg={k:d[k] for k in ('date','exit','series','strike','side','gap')}
        reg.update(hedge_strike=d['hedge_strike'][:,j],hedge_side=d['hedge_side'][:,j],oracle=oracle,**scores)
        np.savez_compressed(Path(out)/f'ledger_{year}_{hor}.npz',**reg)
    return year

def parallel(fn,args,jobs):
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        futures=[pool.submit(fn,*a) for a in args]
        for f in as_completed(futures): print(fn.__name__,f.result(),flush=True)

def assert_selection(lock):
    selected=json.loads(Path(lock).read_text())['selected']
    if any(selected.get(k)!=SIG for k in ('model','bartlett')):raise ValueError('This replay implements the frozen winning specifications')

def dates_and_indices(ledger):
    date=ledger['date']
    dates,inverse=np.unique(date,return_inverse=True)
    return dates,inverse,np.bincount(inverse)

def daily_sample(ledger,baseline):
    dates,group,count=dates_and_indices(ledger)
    np.testing.assert_array_equal(dates,baseline['dates'].astype(int))
    np.testing.assert_array_equal(count,baseline['n'])
    def agg(a):
        return np.bincount(group,weights=a*a)
    labels=baseline['labels'].astype(str).tolist()+['Bartlett_moments_0.8']
    labels=np.asarray(labels)
    ss=np.column_stack((baseline['ss_controls'],agg(ledger['matched_e'])))
    return dict(dates=dates,n=count,labels=labels,ss_controls=ss,ss_model=agg(ledger['model_e']),
                ss_prior=baseline['ss_model'],ss_oracle=agg(ledger['oracle']))

def infer(daily,mask,block,draws):
    ss=daily['ss_controls'][mask]; m=daily['ss_model'][mask]
    n=int(daily['n'][mask].sum()); days=len(m)
    if not days or n<=0: return None
    labels=daily['labels'].tolist(); dates=daily['dates'][mask]
    actual=np.sqrt(m.sum()/n); br=np.sqrt(ss.sum(axis=0)/n)
    gains=100*(1-actual/br); best=int(np.argmin(br))
    out={'n':n,'sessions':days,'first_open':int(dates[0]),'last_open':int(dates[-1]),'model_rmse':float(actual),
         'original_model_rmse':float(np.sqrt(daily['ss_prior'][mask].sum()/n)),
         'oracle_rmse':float(np.sqrt(daily['ss_oracle'][mask].sum()/n)),
         'best_label':labels[best],'best_rmse':float(br[best]),'gain_pct':float(gains[best]),
         'target_rmse_for_4pct':float(.96*br[best])}
    anchor=name(original_frozen()['selected']['control'])
    for lab,idx in [('original_selected',labels.index(anchor)),('matched',len(labels)-1)]:
        out[lab]={'id':labels[idx],'rmse':float(br[idx]),'gain_pct':float(gains[idx])}
    if days<=block:return out
    array=np.column_stack((m,ss))
    cs=np.vstack((np.zeros(array.shape[1]),np.cumsum(np.vstack((array,array[:block])),axis=0)))
    sums=cs[block:block+days]-cs[:days]
    rem=days%block
    partial=cs[rem:rem+days]-cs[:days] if rem else None
    blocks=(days+block-1)//block
    rng=np.random.default_rng(73091)
    boots=np.empty((draws,len(labels)))
    for k in range(0,draws,100):
        b=min(100,draws-k)
        ix=rng.integers(days,size=(b,blocks))
        # Counts avoid materializing a draws by dates by benchmarks tensor.
        cnt=np.zeros((b,days),dtype=float)
        valid=ix[:,:-1] if rem else ix
        np.add.at(cnt,(np.arange(b)[:,None],valid),1.)
        totals=cnt@sums
        if rem:totals+=partial[ix[:,-1]]
        boots[k:k+b]=100*(1-np.sqrt(totals[:,:1]/totals[:,1:]))
    q=np.quantile(boots,[.025,.975],axis=0)
    worst=boots.min(axis=1)
    out['envelope_95']=[float(i) for i in np.quantile(worst,[.025,.975])]
    out['min_individual_lower']=float(q[0].min())
    out['fixed_best_95']=q[:,best].tolist()
    out['original_selected']['ci95']=q[:,labels.index(anchor)].tolist()
    out['matched']['ci95']=q[:,-1].tolist()
    out['controls']=[dict(label=label,rmse=float(r),gain_pct=float(g),low=float(l),high=float(h)) for label,r,g,l,h in zip(labels,br,gains,*q)]
    return out

def summarize(directory,out,full=True):
    directory,out=Path(directory),Path(out);out.mkdir(exist_ok=True,parents=True)
    reports={}
    for hor in (1,2):
        with np.load(directory/f'daily_{hor}.npz',allow_pickle=False) as z:d=dict(z)
        masks={'entire':np.ones(len(d['dates']),bool)}
        if hor==1 and 'original_reserve' in d:masks['original_reserve']=d['original_reserve']
        results={}
        for window,mask in masks.items():
            row=infer(d,mask,5,10000)
            if row is None:continue
            if 'controls' in row:
                controls=row.pop('controls')
                if full:
                    with (out/f'controls_{hor}_{window}.csv').open('w',newline='',encoding='utf8') as fp:
                        wr=csv.DictWriter(fp,fieldnames=list(controls[0]));wr.writeheader();wr.writerows(controls)
            results[window]=row
        if full:
            details={}
            for size in (1,10,20):
                r=infer(d,masks['entire'],size,10000)
                details[str(size)]=r['envelope_95']
            results['block_sensitivity']=details
            annual=[]
            for y in sorted(set(d['dates']//10000)):
                mask=d['dates']//10000==y
                v=infer(d,mask,100000,0)
                annual.append({k:v[k] for k in ('n','sessions','model_rmse','best_rmse','gain_pct','best_label')}|{'year':int(y)})
            with (out/f'annual_{hor}.csv').open('w',newline='',encoding='utf8') as fp:
                wr=csv.DictWriter(fp,fieldnames=list(annual[0])); wr.writeheader();wr.writerows(annual)
        reports[str(hor)]=results
    reports['four_percent_floor']=all(reports[str(h)]['entire']['envelope_95'][0]>4. for h in (1,2))
    save_json(out/'results.json',reports)
    return reports

def export_evidence(ledgers,out):
    ledgers,out=Path(ledgers),Path(out);out.mkdir(exist_ok=True,parents=True)
    for hor in (1,2):
        pieces={}
        for path in sorted(ledgers.glob(f'ledger_*_{hor}.npz')):
            with np.load(path,allow_pickle=False) as z:
                for k in z.files: pieces.setdefault(k,[]).append(z[k])
        d={k:np.concatenate(v) for k,v in pieces.items()}
        with np.load(DATA/f'exec_daily_{hor}.npz',allow_pickle=False) as op: base=dict(op)
        day=daily_sample(d,base)
        if hor==1:
            elig=np.array(sorted(int(x) for x in unseen_openings()))
            mask=(d['date']>=20261116)&(d['gap']==1)&np.isin(d['date'],elig)
            small=np.isin(day['dates'],np.unique(d['date'][mask]))
            if int(day['n'][small].sum())!=mask.sum():raise ValueError('Partial opening date in small reserve')
            day['original_reserve']=small
        np.savez_compressed(out/f'daily_{hor}.npz',**day)
        keys=list(d)
        with gzip.open(out/f'trades_{hor}.csv.gz','wt',newline='') as f:
            wr=csv.writer(f);wr.writerow(keys);wr.writerows(zip(*(d[k] for k in keys)))
