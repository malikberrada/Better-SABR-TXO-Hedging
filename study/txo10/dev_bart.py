"""Independently replay the exact live comparator menu on nonreserved validation targets."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
from better_sabr_txo.data import common
from better_sabr_txo.frozen import read_weights, predict_tree
from better_sabr_txo.policy import solve
from sabrcurve.backend import select
from sabrcurve.exec_eval import policies
from sabrcurve.exec_fit import inputs
from sabrcurve.exec_run import frozen
from sabrcurve.progress import Progress


def year(job):
    panels, history, features, weights, dev, out, y = map_path(job)
    cpu=select('cpu'); fit=frozen(); pr=Progress('off'); tree=read_weights(weights/f'weights_{y}.npz')
    try:
        for h in (1,2):
            days=[];counts=[];sums=[];p=f'{h}_'
            for path in sorted(panels.glob(f'{y}??.npz')):
                with np.load(path) as raw,np.load(history/path.name) as past,np.load(features/path.name) as feat:
                    if p+'date' not in raw:continue
                    d={k[len(p):]:raw[k] for k in raw.files if k.startswith(p)}
                    d.update({k[len(p):]:past[k] for k in past.files if k.startswith(p)})
                    keep=common(d)&~d['held']
                    if not keep.any():continue
                    d={k:v[keep] for k,v in d.items()}
                    train=~feat[p+'held']; np.testing.assert_array_equal(d['strike'],feat[p+'strike'][train]);np.testing.assert_array_equal(d['date'].astype(int),feat[p+'date'][train])
                    def col(k):return feat[p+k][train,2]
                    rhs=.25*predict_tree(tree,col('X'))+.75*col('phys');o={k:col(k) for k in ('ds','dh','sign','qratio','width','offset')}
                    hh,qq,_=solve(o,rhs,True,.03);c=col('cash');last=c[:,0]+c[:,1]*hh+c[:,2]*qq
                _,err,labels=policies(inputs(d,h,cpu,pr),fit,pr)
                if len(labels)!=122:raise ValueError('Wrong comparator count')
                e=np.column_stack((err,last));dt,g,n=np.unique(d['date'].astype(int),return_inverse=True,return_counts=True)
                ss=np.zeros((len(dt),e.shape[1]));np.add.at(ss,g,e**2)
                days.append(dt);counts.append(n);sums.append(ss)
            date=np.concatenate(days);n=np.concatenate(counts)
            with np.load(dev/f'dev_{y}_{h}.npz') as z:
                np.testing.assert_array_equal(z['date'],date);np.testing.assert_array_equal(z['n'],n)
            np.savez_compressed(out/f'compare_{y}_{h}.npz',date=date,n=n,sse=np.vstack(sums),names=np.array(labels+['Bartlett_moments_0.8']))
    finally:cpu.close()
    return y

def map_path(job):return tuple(Path(p) for p in job[:-1])+(job[-1],)

def run(panels,history,features,weights,dev,out,jobs):
    out=Path(out);out.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(jobs) as pool:
        fs=[pool.submit(year,(panels,history,features,weights,dev,out,y)) for y in range(2019,2027) if not (out/f'compare_{y}_2.npz').exists()]
        for f in as_completed(fs):print('Nonreserved 123 Bartlett',f.result(),flush=True)
