"""Apply the December 6 rule to the already designated future calendar reserve."""
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import json,shutil,subprocess,sys
import numpy as np
from sabrcurve.confirm_data import month_panel,months,plus_month
from sabrcurve.exec_data import build
from sabrcurve.exec_prospective import joined_sources
from sabrcurve.floor_forward import START,END,status
from sabrcurve.progress import Progress
from better_sabr_txo.panels import book_context,SEGMENT_ENDS
from better_sabr_txo.features import run as features
from better_sabr_txo.evaluation import fit_year,score_year,daily_sample,summarize

def forward_month(args):
    month,cache,out=args
    cutoff=END[:6]
    terminal=month in (SEGMENT_ENDS-{'202612'}) or month==cutoff
    panel=month_panel(cache,month,month if terminal else plus_month(month))
    payload={}
    if panel:
        end=min(END,plus_month(month)+'28')
        data=build(panel,cache,end,Progress('off'),steps=(1,2))
        context=book_context(panel,cache)
        for h,d in data.items():
            if not d:continue
            pairs=list(zip(d['date'],d['series'],d['side']))
            d['book_stats']=np.array([context[p] for p in pairs])
            d['other_book_stats']=np.array([context[(s,t,-c)] for s,t,c in pairs])
            payload.update({f'{h}_{k}':v for k,v in d.items()})
    temp=out/(month+'.tmp.npz')
    np.savez_compressed(temp,**payload)
    temp.replace(out/(month+'.npz'))
    return month

def run(cache,out,evidence,jobs):
    st=status()
    if st['status']!='ready_to_check_archives':
        return {'first_open':START,'last_close':END,'as_of':st['as_of_exchange_date'],'status':'awaiting_final_close'}
    root=Path(__file__).resolve().parent
    out,cache=Path(out).resolve(),Path(cache).resolve()
    out.mkdir(parents=True,exist_ok=True);pr=Progress('plain')
    joined=joined_sources(cache,jobs,pr)
    for name in ('panels','features','weights','ledgers','reserved','daily'):
        (out/name).mkdir(exist_ok=True)
    series=months('202201',END[:6])
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        tasks=[pool.submit(forward_month,(m,joined,out/'panels')) for m in series if not (out/'panels'/(m+'.npz')).exists()]
        for task in as_completed(tasks): task.result()
    features(joined,out/'panels',out/'features',jobs)
    shutil.copy2(evidence/'weights'/'weights_2026.npz',out/'weights'/'weights_2026.npz')
    fit_year(out/'features',out/'weights',2027)
    for m in months(START[:6],END[:6]):
        payload={}
        with np.load(out/'features'/(m+'.npz'),allow_pickle=False) as z:
            for h in (1,2):
                p=f'{h}_'
                if p+'date' not in z:continue
                sel=(z[p+'date']>=int(START))&(z[p+'exit']<=int(END))
                if sel.any():payload.update({k:z[k][sel] for k in z.files if k.startswith(p)})
        np.savez_compressed(out/'reserved'/(m+'.npz'),**payload)
    for year in (2026,2027):score_year(out/'reserved',out/'weights',out/'ledgers',year)
    subprocess.run([sys.executable,'-m','sabrcurve.exec_prospective','--cache',str(cache),'--jobs',str(jobs),
                    '--out',str(out/'prior'),'--backend','cpu','--progress','plain'],cwd=root,check=True)
    for h in (1,2):
        chunks={}
        for y in (2026,2027):
            with np.load(out/'ledgers'/f'ledger_{y}_{h}.npz',allow_pickle=False) as z:
                for k in z.files:chunks.setdefault(k,[]).append(z[k])
        d={k:np.concatenate(v) for k,v in chunks.items()}
        if not len(d['date']) or min(d['date'])<int(START) or max(d['exit'])>int(END):raise ValueError('Future window mismatch')
        with np.load(out/'prior'/f'horizon_{h}'/'controls_daily.npz',allow_pickle=False) as z: daily=daily_sample(d,dict(z))
        np.savez_compressed(out/'daily'/f'daily_{h}.npz',**daily)
    return summarize(out/'daily',out/'resultats')
