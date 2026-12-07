"""Recalcul des couvertures Better-SABR 0.10 sur options TXO réservées."""
import argparse
import csv
import json
import os
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parent
REF=ROOT/'reference'
sys.path.insert(0,str(REF))
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import numpy as np
from threadpoolctl import threadpool_limits
from txo10 import analysis,candidates,dev_bart,forward,joint,liquidation,panel,quotes,residual,scoring,selection,stack

def integrity():
    for line in (ROOT/'SHA256SUMS').read_text(encoding='utf8').splitlines():
        sha,name=line.split('  ',1)
        if selection.digest(ROOT/name)!=sha:raise ValueError('Empreinte différente pour '+name)
    return scoring.locked(ROOT/'evidence/selection.json')

def validate_choice(d, old, journal=None):
    if d['menu'] != old['menu']:
        raise ValueError('Univers de développement différent')
    differences = []
    for h in ('1', '2'):
        if d['quarters'][h].keys() != old['quarters'][h].keys():
            raise ValueError('Trimestres de développement différents')
        for quarter, b in old['quarters'][h].items():
            a = d['quarters'][h][quarter]
            if (a['reserved_used'] != 0 or a['last_validation_exit'] >= int(quarter) * 100 + 1
                    or any(a[k] != b[k] for k in ('last_validation_exit','n_dates','trades','exact_123'))):
                raise ValueError(f'Population ou chronologie différente pour {quarter}, horizon {h}')
            if a['names'] != b['names']:
                differences.append(dict(horizon=h, trimestre=quarter, noms_locaux=a['names'], noms_publies=b['names']))
            else:
                check = scoring.numerical_check(a['weights'], b['weights'], rtol=4e-5, atol=8e-5)
                if not check['verified']:
                    differences.append(dict(horizon=h, trimestre=quarter, poids=check))
    if journal is not None:
        journal['selection_trimestrielle'] = dict(verified=not differences, differences=differences)
    elif differences:
        raise ValueError(f'Sélection publiée différente: {differences[0]}')


def write_status(out, journal, state):
    payload = dict(statut=state, verifications=journal)
    analysis.write_json(out / 'verification_marche.json', payload)


def print_bartlett(checks):
    for h, item in checks.items():
        counts = item['ss_controls']
        ranking = 'identique' if item['classement_identique'] else 'différent'
        print(f"Bartlett, horizon {h}: {counts['hors_tolerance']}/{counts['total']} sommes hors tolérance "
              f"sur {counts['seances_concernees']} séances. Meilleur local {item['rmse_locale_pb']:.9f} pb. "
              f"Classement des 123 variantes {ranking}.", flush=True)

def market(a,old,journal):
    from sabrcurve.confirm_run import fetch,sources_for
    from sabrcurve.confirm_data import months
    from sabrcurve.dataio import DATA
    from sabrcurve.progress import Progress
    from better_sabr_txo import panels,features
    from txo09 import incumbent,carry_data,references
    r=a.out;ev=r/'evidence';base=REF/'evidence';jobs=a.jobs
    calendar = months('200601','202612')
    hashes=json.loads((DATA/'durable_sources.json').read_text());fetch(a.cache,sources_for(calendar),min(8,2*jobs),Progress('plain'),manifest=hashes)
    bartlett = r / 'bartlett_reserves'
    if a.reprendre_bartlett:
        required = [r / folder / (m + '.npz') for m in calendar
                    for folder in ('panels', 'prepared', 'old/history', 'old/anchors')]
        required.append(r / 'old/index.npz')
        required.extend(bartlett / f'controls_{year}_{h}.npz' for year in range(2019, 2027) for h in (1, 2))
        missing = [p for p in required if not p.is_file()]
        if missing:
            raise FileNotFoundError(f'Reprise incomplète ({missing[0]}). Relancer avec le même --out sans --reprendre-bartlett.')
        print('Reprise des panneaux mensuels et des 16 fichiers annuels Bartlett.', flush=True)
    else:
        panels.prepare(a.cache,r/'panels',jobs);features.run(a.cache,r/'panels',r/'prepared',jobs);incumbent.build(a.cache,r/'panels',r/'old',jobs);carry_data.public_context(a.cache,r/'old',jobs)
        references.rebuild(r/'panels',r/'old/history',r/'prepared',base,bartlett,jobs)
    checks = references.audit_saved(base, bartlett)
    print_bartlett(checks)
    for h, item in checks.items():
        journal['bartlett_'+h] = item
    write_status(r, journal, 'en_cours')
    panel.build(r/'panels',r/'old/history',r/'old/anchors',r/'prepared',r/'panel',jobs);quotes.build(a.cache,r/'quotes',jobs)
    liquidation.run(r/'quotes',r/'panel',r/'old/index.npz',r/'moments',jobs);joint.make_states(r/'panel',r/'old/index.npz',r/'states')
    candidates.train_all(r/'states',r/'moments',r/'dev',jobs);stack.build_development(r/'states',r/'moments',r/'dev',r/'bank',jobs);stack.run_meta(r/'bank',r/'meta',jobs)
    residual.anchors(r/'panels',r/'old/history',r/'refs',jobs);residual.run(r/'states',r/'refs',r/'res',jobs)
    dev_bart.run(r/'panels',r/'old/history',r/'prepared',base/'weights',r/'dev',r/'controls',jobs)
    fresh=selection.freeze(r/'dev',r/'meta',r/'res',r/'controls',r/'selection_recalculee.json');validate_choice(fresh,old,journal)
    write_status(r, journal, 'en_cours')
    ev.mkdir(exist_ok=True,parents=True)
    for filename in ('selection.json','selection.sha256'):(ev/filename).write_bytes((ROOT/'evidence'/filename).read_bytes())
    scored=scoring.run(r/'states',r/'moments',r/'refs',r/'res',r/'dev',r/'meta',r/'panels',ev/'selection.json',r/'transactions_par_an',ev,base,jobs,local_controls=bartlett)
    for h, item in scored.items():
        for key, comparison in item['comparaisons_archives'].items():
            journal[key+'_'+h] = comparison
    for h in (1,2):
        with np.load(ev/f'daily_{h}.npz') as z,np.load(ROOT/'evidence'/f'daily_{h}.npz') as p:
            np.testing.assert_array_equal(z['dates'],p['dates']);np.testing.assert_array_equal(z['n'],p['n'])
            journal['modele_quotidien_'+str(h)] = scoring.numerical_check(z['ss_model'],p['ss_model'],rtol=3e-5,atol=1e-4)
    write_status(r, journal, 'en_cours')
    return ev

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=('publie','marche','prospectif','diagnostic-bartlett'));p.add_argument('--out',type=Path,default=Path('verification_010'));p.add_argument('--cache',type=Path,default=Path('cache_taifex'));p.add_argument('--jobs',type=int,default=4)
    p.add_argument('--reprendre-bartlett',action='store_true',help='Réutiliser les panneaux et les 16 contrôles annuels du même rejeu marché.')
    a=p.parse_args(argv)
    if a.jobs<1 or a.jobs>16:p.error('--jobs doit être compris entre 1 et 16')
    if a.reprendre_bartlett and a.mode!='marche':p.error('--reprendre-bartlett exige le mode marche')
    a.out=a.out.resolve();a.cache=a.cache.resolve();a.out.mkdir(exist_ok=True,parents=True);lock=integrity();ev=ROOT/'evidence'
    with threadpool_limits(1):
        if a.mode=='prospectif':
            print(json.dumps(forward.run(a.cache,a.out,ROOT/'prospectif',REF,a.jobs),ensure_ascii=False,indent=2));return
        if a.mode=='diagnostic-bartlett':
            from txo09.references import audit_saved
            checks = audit_saved(REF/'evidence', a.out/'bartlett_reserves')
            print_bartlett(checks)
            print(a.out/'bartlett_reserves'/'verification_123.json')
            return 0 if all(item['verified'] for item in checks.values()) else 2
        journal = {}
        if a.mode=='marche':
            write_status(a.out, journal, 'en_cours')
            ev=market(a,lock,journal)
        else:
            dev=ev/'developpement';validate_choice(selection.freeze(dev/'dev',dev/'meta',dev/'res',dev/'controls',a.out/'selection_recalculee.json'),lock)
        findings=analysis.audit(ev,a.out/'resultats');reference=json.loads((ROOT/'results/resultats.json').read_text())
        for h in ('1','2'):
            d=findings[h]['primary'];ref=reference[h]['primary']
            metrics = ('rmse','best','gain','low','high')
            summary = scoring.numerical_check([d[k] for k in metrics],[ref[k] for k in metrics],rtol=1e-5,atol=2e-4)
            if a.mode=='marche':journal['resultats_'+h] = summary
            elif not summary['verified']:raise AssertionError(f'Résultats publiés différents à {h} séance(s)')
            print(f"{h} séance(s), {d['trades']} observations. RMSE {d['rmse']:.6f} pb, meilleur Bartlett {d['best']:.6f} pb, gain {d['gain']:+.6f} %, borne basse {d['low']:+.6f} %.")
            with (a.out / 'resultats' / f'bartlett_{h}.csv').open(encoding='utf-8', newline='') as stream:
                gains = [float(row['primary_gain_pct']) for row in csv.DictReader(stream)]
            wins = sum(gain > 0 for gain in gains)
            print(f"RMSE inférieure à celle de {wins} variantes de Bartlett sur {len(gains)}.")
        g=findings['retrospective_grid']['gain'];print(f"Meilleur réglage commun parmi les {len(lock['menu'])} en rétrospective, {g['rule']}. Gains {g['h1']:+.6f} % et {g['h2']:+.6f} %.");print(f"Plancher de 1 % établi aux deux horizons = {findings['test_1pct']}. Plancher de 2 % établi = {findings['test_2pct']}.")
        if a.mode=='marche':
            exact = all(item['verified'] for item in journal.values())
            state = 'conforme_aux_tolerances_publiees' if exact else 'termine_avec_ecarts'
            write_status(a.out, journal, state)
            print(f'Rejeu local terminé. Statut {state}. Rapport {a.out / "verification_marche.json"}')
            return 0 if exact else 2

if __name__=='__main__':raise SystemExit(main())
