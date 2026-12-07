"""Opening-only decisions and a matched ledger independently checked against executable quotes."""
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import json
import numpy as np
from sabrcurve.quoted import option_fee
from sabrcurve.quoted_futures import tx_cashflow
from better_sabr_txo.data import common
from cashflows import portfolio_error, unit_cashflows
from . import candidates, stack, residual
from .joint import read_block,month_shift,concatenate,loss
from .selection import digest,combine


def locked(path):
    path=Path(path)
    if digest(path)!=path.with_suffix('.sha256').read_text().strip():raise ValueError('Selection fingerprint mismatch')
    data=json.loads(path.read_text())
    for key,value in data['source_hashes'].items():
        if digest(Path(__file__).parent/(key+'.py'))!=value:raise ValueError('Changed decision code: '+key)
    if len(set(data['menu']))!=len(data['menu']):raise ValueError('Repeated policy')
    return data

def generate_actions(d,m,a,z,dev,meta,quarter,h):
    if {'cash','exit','held'}&set(d):raise ValueError('Closing data passed to decision')
    coef=stack.weights_at(dev,quarter,h);actions=dict(candidates.enumerate_policies(d,m,coef));r=np.arange(len(d['date']))
    hs,qs,risk=stack.components(d,m,coef);descriptor=stack.descriptors(d,risk)
    for style in stack.STYLES:
        est=stack.load_meta(Path(meta)/f'meta_{quarter}_{h}_{style}.npz')
        for local in (0,1):
            wt=stack.weight_array(descriptor,est,local);hh=(hs*wt).sum(-1);qq=(qs*wt).sum(-1)
            for route in ('physical','spread','adaptive','guarded'):
                j=stack.router(descriptor,est,route);actions[f'ensemble/{style}/{local}/{route}']=(hh[r,j],qq[r,j],j)
    actions.update(residual.all_positions(d,residual.design(d,a),z));return actions

def raw_ledger(panels,y,h):
    data=[];p=f'{h}_'
    for path in sorted(Path(panels).glob(f'{y}??.npz')):
        with np.load(path) as z:
            if p+'date' not in z:continue
            d={k[len(p):]:z[k] for k in z.files if k.startswith(p)}
        mask=d['held']&common(d)
        if not mask.any():continue
        keys=('date','series','close_date','strike','side','ask','settle','mark','bid1','h_strike','h_side','h_bid','h_ask1','tx_bid0','tx_ask0','tx_bid1','tx_ask1','forward')
        data.append({k:d[k][mask] for k in keys})
    return concatenate(data)

def verify_cash(x):
    h=x['h'];q=x['q'];sg=x['orientation'];rank=np.rint(x['strike']).astype(int)//50%5;hedge_rank=np.rint(x['hedge_strike']).astype(int)//50%5
    if np.any(rank!=2) or np.any(hedge_rank==2):raise ValueError('Reservation rule violated')
    if ((q < -1e-10)|(q>2+1e-10)|(np.abs(h)>3+1e-10)|(h*sg < -1e-10)).any():raise ValueError('Position bound violated')
    if not np.isfinite(x["forward"]).all() or np.any(x["forward"] <= 0):
        raise ValueError("Invalid entry forward")
    if "target_cash" in x:
        e = portfolio_error(x, h, q)
    else:
        for key in ("target_ask", "target_exit_bid", "hedge_bid", "hedge_exit_ask"):
            if not np.isfinite(x[key]).all() or np.any(x[key] <= 0):
                raise ValueError("Missing executable quote " + key)
        e = portfolio_error(dict(forward=x["forward"], **unit_cashflows(x)), h, q)
    if not np.isfinite(e).all():
        raise ValueError("Non-finite portfolio cash flow")
    np.testing.assert_allclose(x['error'],e,rtol=2e-12,atol=1e-8)
    return float(np.max(np.abs(e-x['error'])))

def one_year(job):
    states,moments,anchor,res,dev,meta,panels,selection,out,y,h=job;rule=locked(selection)
    lo=y*100+1;hi=(y+1)*100+1;d=read_block(states,lo,hi,h,'held');m=candidates.moments_for(moments,states,lo,hi,h,'held');a=residual.read_anchors(anchor,lo,hi,h,'held')
    with np.load(Path(res)/f'forecast_{y}_{h}_held.npz') as z:
        v=z['m'];np.testing.assert_array_equal(z['date'],d['date']);assert z['audit'][1]<lo*100+1 and z['audit'][2]==0
    raw=raw_ledger(panels,y,h)
    for ka,kb in [('date','date'),('series','series'),('strike','strike'),('side','side'),('exit','close_date'),('hedge_strike','h_strike'),('hedge_side','h_side')]:
        if ka in ('date','exit'):np.testing.assert_array_equal(d[ka],raw[kb].astype(int))
        else:np.testing.assert_array_equal(d[ka],raw[kb])
    days=[];counts=[];grid=[];trades=[]
    for mo in (1,4,7,10):
        qtr=y*100+mo;end=month_shift(qtr,3);ix=(d['date']//100>=qtr)&(d['date']//100<end)
        if not ix.any():continue
        x=candidates.subset(d,ix);mu=candidates.subset(m,ix);anc=candidates.subset(a,ix);rw=candidates.subset(raw,ix);r=np.arange(len(x['date']))
        opening={k:val for k,val in x.items() if k not in ('exit','cash','held')}
        actions=generate_actions(opening,mu,anc,v[ix],dev,meta,qtr,h)
        if list(actions)!=rule['menu']:raise ValueError('The registered menu has changed')
        choice=rule['quarters'][str(h)][str(qtr)]
        if choice['last_validation_exit']>=qtr*100+1 or not x['held'].all():raise ValueError('Time boundary or reservation changed')
        actions['primary']=combine(opening,actions,choice);dt,g,n=np.unique(x['date'],return_inverse=True,return_counts=True)
        ss=[]
        for key,(hh,qq,jj) in actions.items():
            if np.any(hh*x['sg'][r,jj]<-1.e-9) or np.max(np.abs(hh))>3.0000001 or np.min(qq)<-1.e-9 or np.max(qq)>2.00000001:raise ValueError('Inadmissible hedge '+key)
            e=loss(x,hh,qq,jj)
            if not np.isfinite(e).all():raise ValueError('Incomplete candidate ledger '+key)
            ss.append(np.bincount(g,weights=e**2))
        hh,qq,jj=actions['primary'];e=loss(x,hh,qq,jj)
        entry={k:x[k] for k in ('date','exit','series','strike','side')}
        entry.update(leg=jj,h=hh,q=qq,orientation=x['sg'][r,jj],hedge_strike=x['hedge_strike'][r,jj],hedge_side=x['hedge_side'][r,jj],error=e,
              target_ask=rw['ask'],target_exit_bid=rw['bid1'],hedge_bid=rw['h_bid'][r,jj],hedge_exit_ask=rw['h_ask1'][r,jj],
              **{k:rw[k] for k in ('tx_bid0','tx_ask0','tx_bid1','tx_ask1','forward')})
        verify_cash(entry);days.append(dt);counts.append(n);grid.append(np.column_stack(ss));trades.append(entry)
    np.savez_compressed(out/f'scores_{y}_{h}.npz',date=np.concatenate(days),n=np.concatenate(counts),sse=np.vstack(grid));np.savez_compressed(out/f'trades_{y}_{h}.npz',**concatenate(trades));return y,h

def numerical_check(actual, expected, *, rtol, atol):
    actual, expected = np.asarray(actual), np.asarray(expected)
    if actual.shape != expected.shape or not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise ValueError('Dimensions incompatibles ou valeur non finie')
    missed = ~np.isclose(actual, expected, rtol=rtol, atol=atol)
    return dict(verified=not missed.any().item(), hors_tolerance=int(missed.sum()),
                total=actual.size, rtol=rtol, atol=atol,
                difference_maximale=float(np.abs(actual - expected).max()))


def daily_evidence(d, t, local, archived):
    """Use local losses for every strategy. Archived losses only enter equality checks."""
    for key, name in (('date', 'dates'), ('n', 'n')):
        for data in (local, archived):
            np.testing.assert_array_equal(d[key], data[name])
    np.testing.assert_array_equal(local['labels'], archived['labels'])
    dates, group, n = np.unique(t['date'], return_inverse=True, return_counts=True)
    np.testing.assert_array_equal(d['date'], dates)
    np.testing.assert_array_equal(d['n'], n)
    # This comparison is internal to the same replay and must always pass.
    np.testing.assert_allclose(d['sse'][:, 0], local['ss_prior'], rtol=1e-9, atol=1e-6)
    comparisons = {
        'ancre_de_reference': numerical_check(d['sse'][:, 0], archived['ss_prior'], rtol=1e-9, atol=1e-6),
    }
    result = dict(dates=dates, n=n, ss_controls=local['ss_controls'], labels=local['labels'],
                  ss_model=d['sse'][:, -1])
    if 'original_reserve' in archived:
        result['original_reserve'] = archived['original_reserve']
    return result, comparisons


def run(states,moments,anchor,res,dev,meta,panels,selection,out,evidence,references,jobs,*,local_controls=None):
    out,evidence=Path(out),Path(evidence);out.mkdir(exist_ok=True,parents=True);evidence.mkdir(exist_ok=True,parents=True);rule=locked(selection)
    with ProcessPoolExecutor(jobs) as pool:
        fs=[pool.submit(one_year,(states,moments,anchor,res,dev,meta,panels,selection,out,y,h)) for y in range(2019,2027) for h in (1,2)]
        for f in as_completed(fs):print('Locked reserve replay',f.result(),flush=True)
    audit={}
    for h in (1,2):
        pieces=[];tr=[]
        for y in range(2019,2027):
            with np.load(out/f'scores_{y}_{h}.npz') as z:pieces.append(dict(z))
            with np.load(out/f'trades_{y}_{h}.npz') as z:tr.append(dict(z))
        d=concatenate(pieces);t=concatenate(tr);delta=verify_cash(t)
        n=len(t['date']);keys=set(zip(t['date'],t['series'],t['strike'],t['side']))
        if len(keys)!=n or np.any(t['date']>=t['exit']):raise ValueError('Duplicate target or incorrect exit')
        daily_path = f'daily_{h}.npz'
        with (np.load(Path(references) / daily_path) as z,
              np.load(Path(local_controls if local_controls is not None else references) / daily_path) as local):
            result, comparisons = daily_evidence(d, t, local, z)
            if local_controls is None and not all(v['verified'] for v in comparisons.values()):
                raise AssertionError(f'Références historiques différentes à {h} séance(s)')
        np.savez_compressed(evidence/f'daily_{h}.npz',**result)
        np.savez_compressed(evidence/f'grid_{h}.npz',sse=d['sse'][:,:-1],names=np.array(rule['menu']),dates=d['date'],n=d['n'])
        np.savez_compressed(evidence/f'trades_{h}.npz',**t)
        audit[str(h)]=dict(trades=n,sessions=len(d['date']),distinct_opening_contract_keys=len(keys),latest_exit=int(t['exit'].max()),max_cash_replay_error_bp=delta,comparaisons_archives=comparisons)
    (evidence/'verification.json').write_text(json.dumps(audit,indent=2)+'\n');return audit
