from pathlib import Path
import numpy as np
from .surface import WEIGHTS
from .scenarios import scenarios,choose_hq,priors

def load_month(root,m,h,which='all'):
    root=Path(root);pre=f'{h}_'
    with np.load(root/'surface'/(m+'.npz'),allow_pickle=False) as z:
        if pre+'date' not in z:return None
        bits=z[pre+'held']
        use=(~bits if which=='training' else bits if which=='reserved' else np.ones(len(bits),bool))
        if not use.any():return None
        d={k[len(pre):]:z[k][use] for k in z.files if k.startswith(pre)}
    with np.load(root/'anchors'/(m+'.npz'),allow_pickle=False) as z:
        d['baseh']=z[pre+'h'][use];d['baseq']=z[pre+'q'][use]
    d['horizon']=np.full(len(d['date']),h,dtype='i1')
    return d

def opening_rules(d):
    hb,qb=priors(d)
    proposed=[('incumbent',hb[:,2],qb[:,2],np.full(len(hb),2,dtype='i1'))]
    H={};Q={};J={}
    sbase=None
    for config,stress,own,drift,penalty in [
        ('neutral',.0,.15,0.,.04),('illiquid',.8,.20,0.,.04),
        ('carry',.65,.25,1.5,.05),('tail',1.25,.45,.8,.12)]:
        s=scenarios(d,stress,own,drift)
        if config=='illiquid':sbase=s
        for canonical in (False,True):
            h,q,net=choose_hq(d,s,hb,qb,penalty,canonical)
            for menu in ('cost','spread','liquid'):
                j=net.argmin(axis=1) if menu=='cost' else np.full(len(qb),2 if menu=='spread' else 0)
                r=np.arange(len(j));name=f'{config}_'+('bart' if canonical else 'free')+'_'+menu
                proposed.append((name,h[r,j],q[r,j],j))
    sg=d['sign'];ds=d['ds'][:,:1];dh=d['ds'][:,1:]
    for j in (0,1,2):
        jj=np.full(len(hb),j,dtype='i1')
        if j!=2:proposed.append((f'base_leg{j}',hb[:,j],qb[:,j],jj))
        for q in (.0,.35,.7,1.,1.35):
            raw=ds[:,0]-q*dh[:,j]
            h=sg[:,j]*np.clip(sg[:,j]*raw,0.,3.)
            proposed.append((f'canon_{j}_{q}',h,np.full(len(h),q),jj))
    # A change in future exposure is allowed only within the original signed box.
    j=2;sg=sg[:,j];unit=np.clip((d['ask'][:,0]-d['mark'][:,0])/np.maximum(d['risk'],15),0,4)
    for direction in (-1.,1.):
        for num in (.25,.75):
            h=sg*np.clip(sg*(hb[:,j]+direction*num*unit),0,3)
            proposed.append((f'spread_tilt_{direction}_{num}',h,qb[:,j],np.full(len(h),j,dtype='i1')))
    return proposed,sbase

def market_features(d):
    def pos(x):return np.log1p(np.maximum(0,x))
    x=d['mkt'];f=d['fwd'];risk=d['risk'];ds=d['ds'];b=d['bid'];a=d['ask'];mark=d['mark'];c=d['cp']
    def bounded(x):return np.nan_to_num(x,nan=0,posinf=50,neginf=-50).clip(-50,50)
    ratio=lambda x:(x/np.maximum(10,risk))
    ahead=d['curve'];mid=ahead[:,:,5,:];q10=ahead[:,:,2,:];q90=ahead[:,:,8,:]
    bid_d=mark[:,0]-b[:,0];bid_d=np.where(np.isfinite(b[:,0])&(b[:,0]>0),bid_d,mark[:,0])
    M=np.column_stack((d['horizon'],np.log1p(d['days']),d['gap_known'],np.log(risk/60),d['log_skew'],d['nu'],
        (np.char.str_len(d['series'])==6).astype(float),x[:,-1],ds[:,0],d['z'][:,0],c[:,0],
        ratio(a[:,0]-mark[:,0]),ratio(bid_d),pos(a[:,0]-mark[:,0]),ratio(mark[:,0]),d['iv'][:,0],
        x[:,:5]*1e4/risk[:,None],x[:,5],x[:,6:10]*1e4/risk[:,None],x[:,10:13]*1e4/risk[:,None],
        x[:,13],x[:,14]*1e4/risk,(d['tx0']-f)/f*1e4/risk,(d['tx_ask']-d['tx_bid'])/f*1e4/risk,
        pos(mid[:,0,:]),pos(q10[:,0,0]),pos(q90[:,0,0]),pos(d['volume'][:,0]),pos(d['oi'][:,0])))
    features=[]
    for j in range(3):
        k=j+1
        A=np.column_stack((M,ds[:,k],d['z'][:,k],c[:,k],c[:,k]==c[:,0],
            ratio((d['K'][:,k]-d['K'][:,0])*1e4/f),d['ratio'][:,j],d['sign'][:,j],
            pos(a[:,k]-b[:,k]),ratio(b[:,k]-mark[:,k]),ratio(a[:,k]-mark[:,k]),
            pos(mid[:,k,:]),pos(q10[:,k,:]),pos(q90[:,k,:]),pos(d['volume'][:,k]),pos(d['oi'][:,k]),
            ratio(d['synthetic'][:,k,0]-mark[:,k])*d['synthetic'][:,k,3]))
        features.append(bounded(A).astype('f4'))
    return np.stack(features,axis=1)

def compact(job):
    root,out,m=job
    payload={}
    for h in (1,2):
        d=load_month(root,m,h)
        if d is None:continue
        rules,physics=opening_rules(d)
        n=len(d['date']);r=np.arange(n)
        a_h=np.stack([v[1] for v in rules],axis=1);a_q=np.stack([v[2] for v in rules],axis=1);a_j=np.stack([v[3] for v in rules],axis=1).astype('i1')
        xs=market_features(d)
        c=d['cash'];ci=c[r[:,None],a_j]
        e=ci[:,:,0]+ci[:,:,1]*a_h+ci[:,:,2]*a_q
        hb,qb=priors(d)
        raw={k:v for k,v in d.items() if k in ('date','exit','series','K','cp','held','risk','days','gap','horizon','sign','cash','volume','fwd','mark','bid','ask','ds','baseh','baseq','mkt')}
        raw.update(X=xs,action_h=a_h,action_q=a_q,action_j=a_j,action_e=e,names=np.array([v[0] for v in rules]),
                   anchor_h=hb,anchor_q=qb,**{'sc_'+key:v for key,v in physics.items()})
        payload.update({f'{h}_{k}':v for k,v in raw.items()})
    tmp=out/(m+'.tmp.npz');np.savez_compressed(tmp,**payload);tmp.replace(out/(m+'.npz'));return m

def build(root,out,jobs=5):
    from .incumbent import run_parallel
    root,out=Path(root),Path(out);out.mkdir(exist_ok=True,parents=True)
    run_parallel(compact,[(root,out,f.stem) for f in sorted((root/'surface').glob('??????.npz')) if not (out/f.name).exists()],jobs)

def load(root,lo,hi,h,subset='training',keys=None):
    result={}
    for path in sorted(Path(root).glob('??????.npz')):
        if not lo<=int(path.stem)<hi:continue
        with np.load(path,allow_pickle=False) as z:
            pre=f'{h}_'
            if pre+'date' not in z:continue
            is_held=z[pre+'held'];sel=is_held if subset=='reserved' else ~is_held if subset=='training' else np.ones(len(is_held),bool)
            if not sel.any():continue
            for kk in z.files:
                k=kk[len(pre):]
                if not kk.startswith(pre) or (keys is not None and k not in keys): continue
                if k=='names':result[k]=z[kk];continue
                result.setdefault(k,[]).append(z[kk][sel])
    return {k:v if k=='names' else np.concatenate(v) for k,v in result.items()}
