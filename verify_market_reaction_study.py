"""Audit quote timestamps, paired reaction paths and ledger totals."""
import argparse
from datetime import timedelta
from decimal import Decimal as D
from pathlib import Path
import numpy as np
from nba_early_market_features import read
from nba_games import parse_time
from nba_offline_portfolio import reconcile
from study_sources import digest,record


def verify(r,l,hold):
    data=read(r);lock=read(l);reserved={g['game_id'] for g in read(hold)['rows']}
    if digest(l.read_bytes())!=data['lock_sha256']:raise ValueError('Freeze hash mismatch')
    def check(q,when,after=None):
        if q is None:return
        if not parse_time(q['source'])<=parse_time(q['received'])<when or when-parse_time(q['source'])>timedelta(seconds=15) or (after is not None and parse_time(q['source'])<after):raise ValueError('Invalid quote time')
    for p in data['paths']:
        if p['game_id'] in reserved:raise ValueError('Reserved overlap')
        origin=parse_time(p['event_at']);check(p['pre'],origin);check(p['decision'],parse_time(p['decision_at']))
        for h,q in p['path'].items():check(q,origin+timedelta(seconds=int(h)),origin)
    for p in data['individual_event_paths']:
        origin=parse_time(p['event_at']);check(p['pre'],origin);check(p['post_5s'],origin+timedelta(seconds=5),origin)
    paired=[p for p in data['paths'] if all(p['path'].values())];summary={h:float(np.median([abs(p['path'][h]['mid']-p['pre']['mid']) for p in paired])) if paired else None for h in ('1','3','5','10','20')}
    ledgers=[t[s] for t in data['development_trials'] for s in ('normal','stress')]+[x['execution'] for x in data['comparison'].values()]+list(data['filters'].values())
    if lock['trade_choice']:ledgers.append(data['selected_result'])
    for r in ledgers:
        contracts={e['game_id']:{'fee_rate':'0.05'} for e in r['journal']};x=reconcile(r['journal'],'1000',contracts)
        if D(x['ending_cash'])-D(1000)!=D(r['net_profit']):raise ValueError('Cash mismatch')
    return dict(paired_token_paths=len(paired),paired_games=len({p['game_id'] for p in paired}),paired_median_absolute_move=summary,reconciled_ledgers=len(ledgers),independent_scores=None,orders_submitted=0)

if __name__=='__main__':
    p=argparse.ArgumentParser();
    for k in ('results','lock','holdout','out'):p.add_argument(k,type=Path)
    a=p.parse_args();record(a.out,verify(a.results,a.lock,a.holdout))
