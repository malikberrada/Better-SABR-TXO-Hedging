"""Replay all 123 historical Bartlett controls independently from TAIFEX quote panels."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import csv
import json
import numpy as np
from better_sabr_txo.data import common
from better_sabr_txo.evaluation import score_year
from sabrcurve.backend import select
from sabrcurve.exec_run import frozen
from sabrcurve.exec_eval import policies
from sabrcurve.exec_fit import inputs
from sabrcurve.progress import Progress

def replay_year(job):
    panels,history,features,weights,out,yr=job
    score_year(features,weights,out,yr)
    device=select('cpu');pr=Progress('off');fit=frozen()
    try:
        for h in (1,2):
            with np.load(out/f'ledger_{yr}_{h}.npz',allow_pickle=False) as z:last=dict(z)
            totals=[];dates=[];n=[];prior=[];names=None;offset=0
            for path in sorted(Path(panels).glob(f'{yr}??.npz')):
                p=f'{h}_'
                with np.load(path,allow_pickle=False) as z,np.load(Path(history)/path.name,allow_pickle=False) as zhist:
                    if p+'date' not in z:continue
                    d={k[len(p):]:z[k] for k in z.files if k.startswith(p)}
                    d.update({k[len(p):]:zhist[k] for k in zhist.files if k.startswith(p)})
                take=d['held']&common(d)
                if not take.any():continue
                d={k:v[take] for k,v in d.items()}
                pack=inputs(d,h,device,pr)
                positions,err,labels=policies(pack,fit,pr)
                if len(labels)!=122 or not np.isfinite(err).all():raise ValueError('Missing Bartlett')
                ii=slice(offset,offset+len(err));offset+=len(err)
                for a,b in [('date','date'),('close_date','exit'),('series','series'),('strike','strike'),('side','side')]:
                    np.testing.assert_array_equal(d[a].astype(str),last[b][ii].astype(str))
                dt,g,count=np.unique(d['date'].astype(int),return_inverse=True,return_counts=True)
                joined=np.column_stack((err,last['matched_e'][ii]))
                sums=np.zeros((len(dt),joined.shape[1]));np.add.at(sums,g,joined**2)
                dates.append(dt);totals.append(sums);n.append(count);prior.append(np.bincount(g,weights=positions['model'][3]**2))
                names=labels+['Bartlett_moments_0.8']
            if offset!=len(last['date']):raise ValueError('Remaining reference trades')
            np.savez_compressed(out/f'controls_{yr}_{h}.npz',dates=np.concatenate(dates),n=np.concatenate(n),
                ss_controls=np.vstack(totals),ss_prior=np.concatenate(prior),labels=np.array(names))
    finally:device.close()
    return yr

def rebuild(panels,history,features,base,out,jobs):
    base,out=Path(base),Path(out);out.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        fs=[pool.submit(replay_year,(panels,history,features,base/'weights',out,y)) for y in range(2019,2027)]
        for f in as_completed(fs):print('123 Bartlett',f.result(),flush=True)


def read_annual(out, horizon, expected):
    keys = ('dates', 'n', 'ss_controls', 'ss_prior')
    parts = {key: [] for key in keys}
    labels = expected['labels']
    if labels.shape != (123,) or len(set(labels)) != 123:
        raise ValueError('La référence doit contenir 123 variantes distinctes')
    dates = expected['dates']
    for year in range(2019, 2027):
        path = out / f'controls_{year}_{horizon}.npz'
        mask = dates // 10000 == year
        with np.load(path, allow_pickle=False) as annual:
            np.testing.assert_array_equal(annual['labels'], labels)
            for key in ('dates', 'n'):
                np.testing.assert_array_equal(annual[key], expected[key][mask])
            for key in keys:
                values = annual[key]
                if key in ('ss_controls', 'ss_prior'):
                    shape = (int(mask.sum()),) + ((123,) if key == 'ss_controls' else ())
                    if values.shape != shape or not np.isfinite(values).all() or (values < 0).any():
                        raise ValueError(f'{path.name}: valeurs invalides pour {key}')
                parts[key].append(values)
    data = {key: np.concatenate(values) for key, values in parts.items()}
    np.testing.assert_array_equal(data['dates'], dates)
    data['labels'] = labels
    return data


def day_differences(current, reference, dates, counts, writer, labels=None):
    delta = np.abs(current - reference)
    bad = ~np.isclose(current, reference, rtol=3e-6, atol=1e-5)
    index = np.unravel_index(delta.argmax(), delta.shape)
    worst = dict(date=int(dates[index[0]]), local=float(current[index]),
                 reference=float(reference[index]), difference_absolue=float(delta[index]))
    if labels is not None:
        worst['variante'] = str(labels[index[1]])
    for index in zip(*np.nonzero(bad)):
        i = index[0]
        name = str(labels[index[1]]) if labels is not None else 'modele_0.7'
        writer.writerow([dates[i], counts[i], 'ss_controls' if labels is not None else 'ss_prior',
                         name, reference[index], current[index], current[index]-reference[index]])
    return dict(hors_tolerance=int(bad.sum()), total=bad.size,
                seances_concernees=int(np.count_nonzero(bad.reshape(len(dates), -1).any(axis=1))),
                ecart_maximal=worst)


def audit_saved(base, out):
    """Compare the 16 annual checkpoints and write the locally calculated controls for scoring."""
    base, out = Path(base), Path(out)
    check = {}
    for h in (1, 2):
        with np.load(base / f'daily_{h}.npz', allow_pickle=False) as z:
            data = read_annual(out, h, z)
            dates, labels = data['dates'], data['labels']
            differences_path = out / f'ecarts_quotidiens_{h}.csv'
            with differences_path.open('w', encoding='utf8', newline='') as stream:
                writer = csv.writer(stream)
                writer.writerow(['date','couvertures','serie_statistique','variante',
                                 'sse_publiee_pb2','sse_locale_pb2','locale_moins_publiee_pb2'])
                controls = day_differences(data['ss_controls'], z['ss_controls'], dates, data['n'], writer, labels)
                prior = day_differences(data['ss_prior'], z['ss_prior'], dates, data['n'], writer)
            n = int(data['n'].sum())
            actual = np.sqrt(data['ss_controls'].sum(axis=0) / n)
            reference = np.sqrt(z['ss_controls'].sum(axis=0) / n)
            order = np.argsort(actual, kind='stable')
            reference_order = np.argsort(reference, kind='stable')
            check[str(h)] = dict(n=n, sessions=len(dates), controls=len(labels),
                verified=(controls['hors_tolerance'] == 0 and prior['hors_tolerance'] == 0),
                rtol=3e-6, atol=1e-5, ss_controls=controls, ss_prior=prior,
                classement_identique=bool(np.array_equal(order, reference_order)),
                meilleur_local=str(labels[order[0]]), meilleur_reference=str(labels[reference_order[0]]),
                rmse_locale_pb=float(actual.min()), rmse_reference_pb=float(reference.min()),
                largest_rmse_difference_bp=float(np.max(np.abs(actual - reference))))
        np.savez_compressed(out / f'daily_{h}.npz', **data)
    (out / 'verification_123.json').write_text(json.dumps(check, indent=2, allow_nan=False)+'\n', encoding='utf8')
    return check


def verify(panels,history,features,base,out,jobs):
    rebuild(panels,history,features,base,out,jobs)
    check = audit_saved(base, out)
    if not all(item['verified'] for item in check.values()):
        raise AssertionError(f'Rejeu Bartlett divergent. Voir {out}/verification_123.json')
    return check
