"""Frozen two-instrument hedge for the next calendar reserve, selected in the historical audit."""
import csv
import gzip
import json
from pathlib import Path
import numpy as np
from sabrcurve.floor_forward import START, END, status
from . import joint,liquidation,quotes
from .selection import digest

RULE='jointquote/responsive/quotes'

class FrozenTreeEnsemble:
    def __init__(self,arrays):self.trees=arrays
    def predict(self,X):
        X=np.asarray(X,dtype='f4');total=np.zeros((len(X),4));rows=np.arange(len(X))
        for left,right,feat,level,values in self.trees:
            pos=np.zeros(len(X),dtype=int)
            while True:
                active=left[pos]>=0
                if not active.any():break
                i=rows[active];j=pos[active];pos[active]=np.where(X[i,feat[j]]<=level[j],left[j],right[j])
            total+=values[pos]
        return total/len(self.trees)

def export_quote_models(tapes,index,out):
    models,audit=liquidation.train(tapes,liquidation.Market(index),2026);payload={}
    for side,(forest,unit) in enumerate(models):
        payload[f'scale{side}']=unit;payload[f'n{side}']=np.array(len(forest.estimators_))
        for i,est in enumerate(forest.estimators_):
            tr=est.tree_;p=f'{side}_{i}_';payload.update({p+k:v for k,v in zip(('left','right','feat','level','values'),(tr.children_left,tr.children_right,tr.feature,tr.threshold,tr.value[:,:,0]))})
    np.savez_compressed(out,**payload);return audit

def load_models(path):
    with np.load(path) as z:return [(FrozenTreeEnsemble([tuple(z[f'{side}_{i}_{k}'] for k in ('left','right','feat','level','values')) for i in range(int(z[f'n{side}']))]),z[f'scale{side}']) for side in (0,1)]

def holdings(d,m,coef):
    h,q=joint.positions(d,(coef,0));rh,rq,risk=joint.quad(d,m,.75,.9)
    return joint.choose(d,.65*h+.35*rh,.65*q+.35*rq,'quotes',risk)

def check_protocol(modeldir):
    modeldir=Path(modeldir);config=json.loads((modeldir/'protocole.json').read_text());
    if config['rule']!=RULE or config['opens_from']!=START or config['closes_through']!=END:raise ValueError('Prospective rule or dates changed')
    if config['code_sha256']!=digest(__file__):raise ValueError('Prospective decision program changed')
    for name,sha in config['files'].items():
        if digest(modeldir/name)!=sha:raise ValueError('Prospective parameter mismatch for '+name)
    return config

def make_index(cache,dest,first,end,jobs):
    from sabrcurve.confirm_data import futures_info,months
    from txo09.incumbent import run_parallel
    from txo09.carry_data import month_signal
    from txo09.surface import daily_futures,finite
    mm=months(first,end);folder=Path(dest)/'index_months';folder.mkdir(parents=True,exist_ok=True)
    run_parallel(month_signal,[(cache,folder,m) for m in mm if not (folder/(m+'.json')).exists()],jobs)
    fin=futures_info(cache,mm);mkt=daily_futures(cache,mm);dts=sorted(mkt);broad={}
    for m in mm:broad.update(json.loads((folder/(m+'.json')).read_text()))
    b=np.array([broad.get(k,[0.]*26) for k in dts]);X=[];Y=[];expiry=[]
    for i,k in enumerate(dts):
        m=mkt[k];sig=max(.003,.45*m[10]+.35*m[11]+.20*m[12]);base=np.r_[m[:5]/sig,m[5],m[6:10]/sig,m[10:13]/sig,m[13],m[14]/sig,np.eye(5)[min(4,int(m[15]))],np.log(sig/.01)];center=b[max(0,i-20):i].mean(0) if i else b[i]
        X.append(finite(np.r_[base,b[i],b[i]-center]));now=fin[k];ends=[];rets=[]
        for h in (1,2):
            t=dts[i+h] if i+h<len(dts) else None;ends.append(int(t) if t else 99999999);rets.append(np.log(fin[t][1][3]/now[1][3]) if t and fin[t][0]==now[0] and min(fin[t][1][3],now[1][3])>0 else np.nan)
        Y.append(rets);expiry.append(ends)
    path=Path(dest)/'index.npz';np.savez_compressed(path,date=np.array(dts,int),exit=np.array(expiry),X=np.array(X),y=np.array(Y),mkt=np.array([mkt[k] for k in dts]));return path

def openings(d,f,h,device,base,fit):
    from .panel import priors
    # Stock of existing Bartlett anchors is held fixed at its 2026 calibration for this challenger.
    a=priors(d,2026,h,device,fit)
    def join(k):return np.column_stack((d[k],d['h_'+k]))
    def bp(v):return v*1e4/d['forward'][:,None]
    mark=join('settle');mark=np.where(np.isfinite(mark)&(mark>0),mark,join('mark'))
    a.update(codes=np.stack((join('strike'),join('side')),axis=-1),ds=join('delta'),iv=join('iv'),z=join('z'),mark=bp(mark),bid=bp(join('bid')),ask=bp(join('ask')),vol=join('volume'),oi=join('oi'),days=d['days'],f=d['forward'],sabr=np.column_stack((d['atm'],d['rho'],d['nu'])),risk=np.maximum(12.,1e4*d['atm']*np.sqrt(h/252)),date=d['date'].astype('i4'),series=d['series'],sign=f['sign'],baseh=base[:,0],baseq=base[:,1],lag=f['X'][:,:,-6:-1],width=d['tx_ask0']-d['tx_bid0'],future=np.column_stack([d[k] for k in ('tx0','tx_open','tx_high','tx_low','tx_last','tx_settle','next_tx')]),horizon=np.full(len(d['date']),h,'i1'))
    return a

def forward_scores(cache,ref,out,models_dir,jobs,first_open=START,last_close=END):
    from better_sabr_txo.data import common
    from better_sabr_txo.panels import SEGMENT_ENDS
    from sabrcurve.backend import select
    from sabrcurve.confirm_data import months,month_panel,plus_month
    from sabrcurve.exec_history import BidAskHistory
    from sabrcurve.exec_run import frozen
    from txo09.incumbent import history_columns
    from .analysis import interval
    from .scoring import verify_cash
    from .candidates import subset
    cache,ref,out,models_dir=map(Path,(cache,ref,out,models_dir));out.mkdir(exist_ok=True,parents=True)
    stream=BidAskHistory();fit=frozen();index=make_index(cache,out,'201801',last_close[:6],jobs);market=liquidation.Market(index)
    trees=load_models(models_dir/'liquidation_2026.npz');quot=out/'quotes';quotes.build(cache,quot,jobs,first_open[:6],last_close[:6]);pr={}
    for h in (1,2):
        with gzip.open(ref/'prior'/f'horizon_{h}'/'trades.csv.gz','rt',newline='') as f:
            pr[h]={(row['date'],row['close_date'],row['series'],float(row['strike']),int(row['side'])):(float(row['model_h']),float(row['model_q'])) for row in csv.DictReader(f) if row['menu'].lower() in ('1','true')}
    with np.load(models_dir/'joint_202610.npz') as zz:thetas={h:zz[f'h{h}'] for h in (1,2)}
    parts={1:[],2:[]};cpu=select('cpu')
    try:
        for mo in months('201801',last_close[:6]):
            frame=month_panel(cache,mo,mo if mo==last_close[:6] or mo in (SEGMENT_ENDS-{'202612'}) else plus_month(mo));data={};fd={}
            if mo>=first_open[:6]:
                with np.load(ref/'panels'/(mo+'.npz')) as rr,np.load(ref/'features'/(mo+'.npz')) as fe:
                    for h in (1,2):
                        p=f'{h}_';
                        if p+'date' not in rr:continue
                        d={k[len(p):]:rr[k] for k in rr.files if k.startswith(p)};mask=common(d)&d['held']&(d['date']>=first_open)&(d['close_date']<=last_close)
                        if not mask.any():continue
                        data[h]=subset(d,mask);fmask=fe[p+'held']&(fe[p+'date']>=int(first_open))&(fe[p+'exit']<=int(last_close));fd[h]={k:fe[p+k][fmask] for k in ('X','sign','cash','date','series','strike','side')}
                        for k in ('date','series','strike','side'):np.testing.assert_array_equal(data[h][k].astype(str),fd[h][k].astype(str))
            history_columns(stream,frame,data,cache)
            if not data:continue
            with np.load(quot/(mo+'.npz')) as zz:qt={k:zz[k] for k in ('day','ser','k','cp','x') if k in zz}
            for h,d in data.items():
                f=fd[h];keys=zip(d['date'],d['close_date'],d['series'],d['strike'],d['side']);base=np.array([pr[h].pop(k) for k in keys]);a=openings(d,f,h,cpu,base,fit);m=liquidation.reference_quotes(qt,a,h,market,trees)
                # The shared historical feature builder carries these fields through without using them as predictors.
                a.update(exit=d['close_date'].astype(int),held=d['held'],cash=f['cash']);x=joint.design(a,market);opening={k:v for k,v in x.items() if k not in ('exit','held','cash')}
                hh,qq,jj=holdings(opening,m,thetas[h]);i=np.arange(len(jj));e=joint.loss(x,hh,qq,jj)
                t=dict(date=x['date'],exit=x['exit'],series=x['series'],strike=x['strike'],side=x['side'],h=hh,q=qq,orientation=x['sg'][i,jj],hedge_strike=x['hedge_strike'][i,jj],hedge_side=x['hedge_side'][i,jj],error=e,target_ask=d['ask'],target_exit_bid=d['bid1'],hedge_bid=d['h_bid'][i,jj],hedge_exit_ask=d['h_ask1'][i,jj],**{k:d[k] for k in ('tx_bid0','tx_ask0','tx_bid1','tx_ask1','forward')});verify_cash(t);parts[h].append(t)
    finally:cpu.close()
    report=dict(rule=RULE,completed=True,first_open=first_open,last_close=last_close)
    for h in (1,2):
        if pr[h] or not parts[h]:raise ValueError('Incomplete prospective common ledger')
        led=joint.concatenate(parts[h]);np.savez_compressed(out/f'trades_{h}.npz',**led);dt,g,n=np.unique(led['date'],return_inverse=True,return_counts=True)
        with np.load(ref/'daily'/f'daily_{h}.npz') as z:
            np.testing.assert_array_equal(dt,z['dates']);np.testing.assert_array_equal(n,z['n']);assert len(z['labels'])==123
            daily=dict(dates=dt,n=n,ss_controls=z['ss_controls'],labels=z['labels'],ss_model=np.bincount(g,weights=led['error']**2),ss_old09=z['ss_prior'])
        np.savez_compressed(out/f'daily_{h}.npz',**{k:v for k,v in daily.items() if k!='ss_old09'});v=interval(daily,np.ones(len(n),bool),5);v.pop('old09_gain');v.pop('old09_rmse');report[str(h)]=v
    lower=min(report[str(h)].get('low',np.inf) for h in (1,2)) if all('low' in report[str(h)] for h in (1,2)) else None
    report.update(lower_common=lower,test_1pct=bool(lower is not None and lower>1.),test_2pct=bool(lower is not None and lower>2.));return report

def run(cache,out,models_dir,refs,jobs):
    check_protocol(models_dir);st=status()
    if st['status']!='ready_to_check_archives':return dict(rule=RULE,first_open=START,last_close=END,as_of_exchange_date=st['as_of_exchange_date'],status=st['status'],completed=False)
    from forward_study import run as build_refs
    cache,out=Path(cache).resolve(),Path(out).resolve();ref=out/'reference';build_refs(cache,ref,Path(refs)/'evidence',jobs)
    report=forward_scores(cache/'execution-forward-market',ref,out,models_dir,jobs);(out/'prospectif.json').write_text(json.dumps(report,indent=2)+'\n');return report
