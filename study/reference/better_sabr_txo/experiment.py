"""Walk-forward selection and a single evaluation of the two held-out horizons."""
import csv
from pathlib import Path
import gzip
import hashlib
import json
from itertools import product
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
from .policy import fit_forest,solve

PREP = ('X','y','phys','cash','ds','dh','sign','qratio','width','offset','same','distance','risk')
LEAVES=(64,256)
MIX=(0.,.35,.75,1.)
MENUS=('spread','near','liquid','risk','vertical')
YEARS=(2011,2014,2016,2019)
FAMILY_WEIGHT=(.45,.55)
EXTRA_REG=.03

def signatures():
    for leaf in LEAVES:
        for blend in MIX:
            if blend==1. and leaf!=LEAVES[0]:continue
            for menu in MENUS:
                yield f'moment/{leaf}/{blend:.2f}/{menu}'
    for q in ('ratio','unit','blend'):
        for scale in (.5,1.):
            for menu in ('spread','near','vertical'):
                yield f'vertical/{q}/{scale:.2f}/{menu}'

def load_arrays(root,year,train,horizon=None):
    start=year-5 if train else year
    stop=year if train else year+1
    collected={}
    for path in sorted(Path(root).glob('??????.npz')):
        if not start<=int(path.stem[:4])<stop: continue
        with np.load(path,allow_pickle=False) as block:
            for step in ((1,2) if horizon is None else (horizon,)):
                prefix=f'{step}_'
                if prefix+'date' not in block:continue
                held=block[prefix+'held']
                exit_=block[prefix+'exit']
                if train:
                    mask=~held & (exit_<year*10000+101)
                else:
                    mask=~held if year<2019 else held
                    if year<2019:
                        fold_end=next(y for y in YEARS if y>year)
                        mask &= (exit_<fold_end*10000+101)
                if not mask.any(): continue
                if train:
                    x=block[prefix+'X'][mask]
                    y=block[prefix+'y'][mask]
                    k=block[prefix+'hedge_strike'][mask]
                    s=block[prefix+'hedge_side'][mask]
                    unique=np.ones(k.shape,dtype=bool)
                    for j in (1,2):
                        unique[:,j]=~((k[:,j,None]==k[:,:j])&(s[:,j,None]==s[:,:j])).any(axis=1)
                    d={'X':x[unique],'y':y[unique],'exit':exit_[mask],'held':held[mask]}
                else:
                    d={k[len(prefix):]:block[k][mask] for k in block.files if k.startswith(prefix) and k!=prefix+'y'}
                for key,values in d.items(): collected.setdefault(key,[]).append(values)
    return {k:np.concatenate(v) for k,v in collected.items()}

def train_model(root,year,leaves):
    d=load_arrays(root,year,True)
    if d['held'].any() or d['exit'].max()>=year*10000+101: raise ValueError('Training boundary')
    fits={leaf:fit_forest(d['X'],d['y'],{'leaf':leaf}) for leaf in leaves}
    return fits,{'year':int(year),'latest_training_exit':int(d['exit'].max()),
                 'nonreserved_target_horizons':len(d['exit']),'distinct_target_hedge_horizons':len(d['y'])}

def choose_leg(d,menu,scores):
    n=len(scores)
    if menu in ('spread','near','liquid'):
        return np.full(n,{'spread':2,'near':1,'liquid':0}[menu],dtype=int)
    if menu=='risk':return scores.argmin(axis=1)
    # Prioritize the closest physical strike of the same option type.
    distance=np.abs(d['distance'])+4*(~d['same'])+.2*np.log1p(d['width'].clip(0,15))
    return distance.argmin(axis=1)

def propose(d,signature,expected,canonical):
    family,a,b,menu=signature.split('/')
    n=len(d['date']); rows=np.arange(n)
    if family=='moment':
        key=int(a),float(b),canonical
        hs,qs,cost=expected[key]
    else:
        q0=d['qratio'].clip(0,2)
        target={'ratio':q0,'unit':np.where(d['same'],1,q0),'blend':np.where(d['same'],.5*(1+q0),q0)}[a]
        qs=np.clip(target/(1+2*d['width']),0,2)
        raw=d['ds']-d['dh']*qs
        hs=d['sign']*np.clip(d['sign']*raw*(1. if canonical else float(b)),0,3)
        cost=np.zeros_like(qs)
    which=choose_leg(d,menu,cost)
    h,q=hs[rows,which],qs[rows,which]
    c=d['cash'][rows,which]
    return c[:,0]+h*c[:,1]+q*c[:,2],which,h,q

def compute_solutions(d,models,actions):
    cache={}
    for leaf,tree in models.items():
        reg,scale=tree
        relevant={float(spec.split('/')[2]) for spec in actions if spec.startswith(f'moment/{leaf}/')}
        if not relevant:continue
        pred=None
        if any(k!=1. for k in relevant):
            pred=np.stack([reg.predict(d['X'][:,j])*scale for j in range(3)],axis=1)
        for blend in sorted(relevant):
            estimates=d['phys'] if blend==1 else (1-blend)*pred+blend*d['phys']
            for canonical in (False,True):
                handles=[]
                for j in range(3):
                    o={k:d[k][:,j] for k in ('ds','dh','sign','qratio','width','offset')}
                    handles.append(solve(o,estimates[:,j],canonical,EXTRA_REG))
                cache[leaf,blend,canonical]=tuple(np.stack(v,axis=1) for v in zip(*handles))
    return cache

def save_json(path, value):
    Path(path).write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')

def cv_year(root,out,year):
    fits,audit=train_model(root,year,LEAVES)
    actions=list(signatures())
    ans={'year':year,'train':audit,'horizons':{}}
    for hor in (1,2):
        d=load_arrays(root,year,False,hor)
        if d['held'].any():raise ValueError('Cross-sectional reserve used for validation')
        sol=compute_solutions(d,fits,actions)
        rows={}
        for sig in actions:
            for canonical in (False,True):
                e=propose(d,sig,sol,canonical)[0]
                rows[('bartlett:' if canonical else 'model:')+sig]=float(e@e)
        ans['horizons'][str(hor)]={'n':len(d['date']),'ss':rows}
    save_json(Path(out)/f'cv_{year}.json',ans)
    return year

def run_cv(root,out,jobs):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        work=[pool.submit(cv_year,root,out,y) for y in range(2011,2019) if not (out/f'cv_{y}.json').exists()]
        for f in as_completed(work): print('Validated',f.result(),flush=True)
    cv=[json.loads((out/f'cv_{y}.json').read_text()) for y in range(2011,2019)]
    anchor='bartlett:vertical/ratio/1.00/spread'
    ratios={}
    for a,b in zip(YEARS,YEARS[1:]):
        for h in ('1','2'):
            records=[v['horizons'][h] for v in cv if a<=v['year']<b]
            for key in records[0]['ss']:
                ar=np.sqrt(sum(r['ss'][key] for r in records)/sum(r['ss'][anchor] for r in records))
                ratios.setdefault(key,[]).append(float(ar))
    table={k:{'ratios':v,'objective':FAMILY_WEIGHT[0]*np.mean(v)+FAMILY_WEIGHT[1]*max(v)} for k,v in ratios.items()}
    chosen={tag:min([k for k in table if k.startswith(tag+':')],key=lambda k:(table[k]['objective'],k)).split(':',1)[1]
            for tag in ('model','bartlett')}
    save_json(out/'validation.json',{'selected':chosen,'validation':table,'fits':[v['train'] for v in cv],
                          'observations':{str(v['year']):{h:s['n'] for h,s in v['horizons'].items()} for v in cv}})
    return chosen
