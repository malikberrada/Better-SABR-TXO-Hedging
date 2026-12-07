"""Revaloriser les positions TXO publiées aux cours d'exécution des CSV TAIFEX."""
import argparse
from collections import defaultdict
from datetime import datetime
import hashlib
import json
from pathlib import Path

from reproduire import ROOT, integrity
from cashflows import PRICE_FIELDS, quote_fingerprint
import numpy as np
from threadpoolctl import threadpool_limits
from sabrcurve.confirm_data import futures_info
from sabrcurve.durable_flow import monthly_flow
from sabrcurve.market import reserved
from sabrcurve.progress import Progress
from sabrcurve.quoted import option_fee
from sabrcurve.quoted_futures import closing_quotes, tx_cashflow
from txo10.analysis import interval


METRICS = ('rmse', 'best', 'gain', 'low', 'high')


def forward_by_series(book):
    # Same put-call parity rule as sabrcurve.market.prepare on nonreserved strikes.
    pairs = defaultdict(list)
    for (series, strike, side), call in book.items():
        if side != 1 or reserved(strike):
            continue
        put = book.get((series, strike, -1))
        if put is not None and np.isfinite(call[8]) and np.isfinite(put[8]):
            pairs[series].append((abs(call[8] - put[8]), strike + call[8] - put[8]))
    return {s: float(np.median([v for _, v in sorted(values)[:9]]))
            for s, values in pairs.items() if len(values) >= 5}


def index_trades(month):
    trades, prices = {}, {}
    events = defaultdict(list)
    for h in (1, 2):
        with np.load(ROOT/'evidence'/f'trades_{h}.npz', allow_pickle=False) as z:
            mask = z['date']//100 == month if month is not None else np.ones(len(z['date']), bool)
            if not mask.any():
                raise ValueError(f'Aucune couverture à {h} séance(s) sur la période demandée')
            t = {k: z[k][mask] for k in ('date','exit','series','strike','side',
                                         'hedge_strike','hedge_side','h','q')}
        trades[h] = t
        prices[h] = {k: np.full(len(t['date']), np.nan) for k in PRICE_FIELDS}
        for field in ('date', 'exit'):
            for i, day in enumerate(t[field]):
                events[int(day)].append((h, i, field))
    return trades, prices, events


def read_market(cache, months, events, trades, prices):
    manifest = json.loads((ROOT/'reference/sabrcurve/data/durable_sources.json').read_bytes())
    calendar = {}
    raw_count = 0
    progress = Progress('off')
    for month in months:
        for asset in ('opt','fut'):
            path = cache / f'{asset}_{month}.csv'
            with path.open('rb') as stream:
                digest = hashlib.file_digest(stream, 'sha256').hexdigest()
            if digest != manifest[path.name]:
                raise ValueError(f'Empreinte TAIFEX différente pour {path.name}')
            raw_count += 1
        daily = monthly_flow(cache, month)
        info = futures_info(cache, (month,))
        futures = closing_quotes(cache, (month,), progress)
        calendar.update({int(day): record[0] for day, record in info.items()})
        for day in sorted(int(k) for k in info if int(k) in events):
            date = str(day)
            book = daily[date]
            forward = forward_by_series(book)
            bid, ask = futures.get((date, info[date][0]), (np.nan, np.nan))
            for h, i, field in events[day]:
                t, p = trades[h], prices[h]
                series = t['series'][i]
                target = book[series, t['strike'][i], t['side'][i]]
                hedge = book[series, t['hedge_strike'][i], t['hedge_side'][i]]
                if field == 'date':
                    p['target_ask'][i], p['hedge_bid'][i] = target[7], hedge[6]
                    p['tx_bid0'][i], p['tx_ask0'][i] = bid, ask
                    p['forward'][i] = forward[series]
                else:
                    p['target_exit_bid'][i], p['hedge_exit_ask'][i] = target[6], hedge[7]
                    p['tx_bid1'][i], p['tx_ask1'][i] = bid, ask
        if month.endswith('12') or month == months[-1]:
            print(f'Cotations vérifiées jusqu’à {month}.', flush=True)
    index = {day: i for i, day in enumerate(sorted(calendar))}
    for h, t in trades.items():
        for entry, exit_day in set(zip(t['date'], t['exit'])):
            if index[exit_day] - index[entry] != h or calendar[entry] != calendar[exit_day]:
                raise ValueError(f'Calendrier ou contrat TX différent pour {entry} et {exit_day}')
    return raw_count


def cash_errors(t, p):
    target = p['target_exit_bid'] - p['target_ask'] - option_fee(p['target_ask'], p['target_exit_bid'])
    hedge = p['hedge_bid'] - p['hedge_exit_ask'] - option_fee(p['hedge_bid'], p['hedge_exit_ask'])
    future = tx_cashflow(t['h'], p['tx_bid0'], p['tx_ask0'], p['tx_bid1'], p['tx_ask1'])
    errors = (target + t['q'] * hedge + future) * 1e4 / p['forward']
    if not np.isfinite(errors).all():
        raise ValueError('Une couverture présente un flux ou un forward manquant')
    return errors


def score(h, month, t, p):
    errors = cash_errors(t, p)
    # Verify every exchange price without redistributing the historical monthly books.
    manifest = json.loads((ROOT / "evidence/quote_fingerprints.json").read_bytes())[str(h)]
    entry_months = t["date"] // 100
    for period in np.unique(entry_months):
        if quote_fingerprint(p, entry_months == period) != manifest[str(period)]:
            raise ValueError(f"Exchange quotes differ in {period}, horizon {h}")
    with np.load(ROOT/'evidence'/f'trades_{h}.npz', allow_pickle=False) as original:
        mask = original['date']//100 == month if month is not None else slice(None)
        archived = original['error'][mask]
        np.testing.assert_allclose(errors, archived, rtol=2e-12, atol=1e-8)
        max_error = float(np.abs(errors-archived).max())
    dates, group, n = np.unique(t['date'], return_inverse=True, return_counts=True)
    with np.load(ROOT/'evidence'/f'daily_{h}.npz', allow_pickle=False) as source:
        mask = source['dates']//100 == month if month is not None else slice(None)
        np.testing.assert_array_equal(dates, source['dates'][mask])
        np.testing.assert_array_equal(n, source['n'][mask])
        data = dict(dates=dates, n=n, ss_model=np.bincount(group, weights=errors**2),
                    ss_controls=source['ss_controls'][mask], labels=source['labels'])
    result = interval(data, np.ones(len(n), dtype=bool), 5)
    competitors = np.sqrt(data['ss_controls'].sum(axis=0) / n.sum())
    metrics = {k: result[k] for k in METRICS if k in result}
    return dict(**metrics, couvertures=int(n.sum()), seances=len(n), meilleur_bartlett=result['label'],
                variantes_battues=int(np.count_nonzero(competitors > result['rmse'])),
                ecart_max_flux_reference_pb=max_error)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=Path('cache_taifex'))
    parser.add_argument('--out', type=Path, default=Path('verification_positions_taifex'))
    parser.add_argument('--mois', help='Limiter le contrôle aux ouvertures du mois AAAAMM.')
    args = parser.parse_args(argv)
    if args.mois:
        try:
            if len(args.mois) != 6:
                raise ValueError()
            datetime.strptime(args.mois,'%Y%m')
        except ValueError:
            parser.error('--mois doit être au format AAAAMM')
    month = int(args.mois) if args.mois else None
    integrity()
    t, p, events = index_trades(month)
    months = sorted({str(day)[:6] for day in events})
    with threadpool_limits(1):
        raw_count = read_market(args.cache, months, events, t, p)
        results = {str(h): score(h, month, t[h], p[h]) for h in (1,2)}
    if month is None:
        original = json.loads((ROOT/'results/resultats.json').read_bytes())
        for h, item in results.items():
            for key in METRICS:
                if format(item[key], '.6f') != format(original[h]['primary'][key], '.6f'):
                    raise AssertionError(f'Résultat publié différent à six décimales pour {h}, {key}')
    payload = dict(positions='portefeuilles publiés 0.10.0', cotations='CSV TAIFEX vérifiés par SHA-256',
                   controles_bartlett='sommes quotidiennes publiées des 123 variantes',
                   periode=month if month is not None else '2019-2026', fichiers_taifex=raw_count, horizons=results)
    if month is None:
        payload['metriques_principales_identiques_a_six_decimales'] = True
    args.out.mkdir(exist_ok=True, parents=True)
    filename = 'positions_taifex.json' if month is None else f'positions_taifex_{month}.json'
    path = args.out / filename
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf8')
    for h, item in results.items():
        print(f"{h} séance(s), {item['couvertures']} couvertures, RMSE {item['rmse']:.6f} pb, "
              f"meilleur Bartlett {item['best']:.6f} pb, gain {item['gain']:+.6f} %, "
              f"{item['variantes_battues']}/123 variantes battues.")
        if 'low' in item:
            print(f"Intervalle du gain à 95 % [{item['low']:+.6f} %, {item['high']:+.6f} %].")
    print(path)


if __name__ == '__main__':
    main()
