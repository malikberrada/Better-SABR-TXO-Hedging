"""Session-clustered inference for the primary rule and a simultaneous finite-grid audit."""
import csv
import json
from pathlib import Path
import numpy as np
from txo09.grid_audit import bootstrap
from .scoring import verify_cash,locked

def write_json(path,x):path.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf8')

def point(d, sel):
    control_sums = d["ss_controls"][sel].sum(axis=0)
    best = int(control_sums.argmin())
    count = int(d["n"][sel].sum())
    benchmark = float(np.sqrt(control_sums[best] / count))
    model = float(np.sqrt(d["ss_model"][sel].sum() / count))
    result = dict(trades=count, sessions=int(sel.sum()), first_open=int(d["dates"][sel].min()),
                  last_open=int(d["dates"][sel].max()), rmse=model, best=benchmark,
                  label=str(d["labels"][best]), gain=100 * (1 - model / benchmark),
                  reduction_bp=benchmark-model, target_1pct_rmse=.99*benchmark,
                  target_2pct_rmse=.98*benchmark)
    # The sealed prospective program consumes these internal fields before returning its report.
    if "ss_old09" in d:
        anchor = float(np.sqrt(d["ss_old09"][sel].sum() / count))
        result.update(old09_rmse=anchor, old09_gain=100 * (1-anchor/benchmark))
    return result


def interval(d,sel,block):
    result=point(d,sel);ns=result['sessions']
    if ns>=block:
        gain,lo,hi,_,_=bootstrap(d['ss_model'][sel,None],d['ss_controls'][sel],block,10000)
        np.testing.assert_allclose(gain[0],result['gain'],rtol=0,atol=1e-11);result.update(low=float(lo[0]),high=float(hi[0]));
    return result

def audit(evidence,results):
    evidence=Path(evidence);results=Path(results);results.mkdir(exist_ok=True,parents=True);rule=locked(evidence/'selection.json');out={};rows={};coverage={}
    for h in (1,2):
        with np.load(evidence/f'daily_{h}.npz') as z:d=dict(z)
        with np.load(evidence/f'trades_{h}.npz') as z:t=dict(z)
        dt,g,n=np.unique(t['date'],return_inverse=True,return_counts=True);np.testing.assert_array_equal(d['dates'],dt);np.testing.assert_array_equal(d['n'],n)
        np.testing.assert_allclose(np.bincount(g,weights=t['error']**2),d['ss_model'],atol=1e-7,rtol=1e-12);error=verify_cash(t)
        if len(d['labels'])!=123 or len(set(d['labels']))!=123:raise ValueError('123 unique competitors required')
        all_=np.ones(len(dt),bool);ent=interval(d,all_,5);windows={}
        for begin,end in [(2019,2022),(2023,2026)]:
            mask=(dt//10000>=begin)&(dt//10000<=end);windows[f'{begin}-{end}']=interval(d,mask,5)
        if 'original_reserve' in d:windows['original_nine_openings']=interval(d,d['original_reserve'],5)
        annual=[{'year':int(y),**point(d,dt//10000==y)} for y in np.unique(dt//10000)]
        with (results/f'annual_{h}.csv').open('w',newline='',encoding='utf8') as f:
            wr=csv.DictWriter(f,list(annual[0]));wr.writeheader();wr.writerows(annual)
        br=np.sqrt(d['ss_controls'].sum(axis=0)/sum(d['n']));lab=d['labels'];gain=100*(1-ent['rmse']/br)
        with (results/f'bartlett_{h}.csv').open('w',newline='',encoding='utf8') as f:
            wr=csv.writer(f);wr.writerow(['rank','rule','rmse_bp','primary_gain_pct']);wr.writerows([(rank+1,lab[j],br[j],gain[j]) for rank,j in enumerate(np.argsort(br))])
        out[str(h)]=dict(primary=ent,blocks={str(b):interval(d,all_,b)['low'] for b in (1,10,20)},windows=windows,independent_cash_replay_max_difference_bp=error)
        with np.load(evidence/f'grid_{h}.npz') as z:
            np.testing.assert_array_equal(z['dates'],dt);np.testing.assert_array_equal(z['n'],n);np.testing.assert_array_equal(z['names'],rule['menu']);ss=z['sse'];names=list(z['names']);N=len(names)
        ag,al,ah,sb,crit=bootstrap(ss,d['ss_controls']);rows[h]=dict(gain=ag,low=al,high=ah,sim=sb)
        coverage[str(h)]=dict(best_point=float(max(ag)),best_point_rule=str(names[np.argmax(ag)]),best_lower_raw=float(max(al)),best_lower_sim=float(max(sb)),best_lower_sim_rule=str(names[np.argmax(sb)]),critical=crit)
    with (results/'audit_grille.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.writer(f);w.writerow(['policy']+[f'{k}_{h}' for h in (1,2) for k in rows[h]]);w.writerows([[name]+[rows[h][k][i] for h in (1,2) for k in rows[h]] for i,name in enumerate(names)])
    grid=dict(candidates=N,by_horizon=coverage)
    for k in ('gain','low','sim'):
        z=np.minimum(rows[1][k],rows[2][k]);best=int(np.argmax(z));grid[k]=dict(max_joint=float(z[best]),rule=str(names[best]),h1=float(rows[1][k][best]),h2=float(rows[2][k][best]),exceeds_1=int((z>1.).sum()),exceeds_2=int((z>2.).sum()))
    lb=min(out[str(h)]['primary']['low'] for h in (1,2));out.update(lower_common=lb,test_1pct=bool(lb>1),test_2pct=bool(lb>2),multiplicity='Each primary horizon uses the lower 2.5th percentile. Bonferroni controls the two one-sided statements approximately at familywise 95%; the exploratory grid additionally uses a centred max-t over all policies per horizon.',retrospective_grid=grid)
    write_json(results/'resultats.json',out);return out
