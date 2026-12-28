"""Validate trade research receipts, independently reconcile ledgers and enforce holdout floor."""
import argparse
from decimal import Decimal as D
from pathlib import Path
from nba_early_market_features import read, evaluate
from nba_offline_portfolio import reconcile
from study_sources import digest, record


def verify(args):
    f=read(args.forecasts); lock=read(args.lock); report=read(args.results); holdout=read(args.holdout)
    if lock['forecasts_sha256']!=digest(args.forecasts.read_bytes()) or report['lock_sha256']!=digest(args.lock.read_bytes()):raise ValueError('Freeze receipt changed')
    rows=f['predictions']; names=set(rows[0]['predictions']); ids={r['game_id'] for r in rows}
    if any(set(r['predictions'])!=names or any(not 0<=p<=1 for p in r['predictions'].values()) for r in rows):raise ValueError('Inconsistent probabilities')
    if len({(r['game_id'],r['period']) for r in rows})!=len(rows):raise ValueError('Duplicate checkpoint')
    if ids&{r['game_id'] for r in holdout['rows']}:raise ValueError('Reserved game overlap')
    count=0
    def check(t,fee):
        nonlocal count
        journal=t['journal']; contracts={r['game_id']:{'fee_rate':fee} for r in journal}
        ledger=reconcile(journal,'1000',contracts)
        if D(ledger['ending_cash'])-D(1000)!=D(t['net_profit']) or D(ledger['fees'])!=D(t['fees']):raise ValueError('Recomputed cash or fees disagree')
        count+=1
    for split,section in (([r for r in rows if r['date']<=lock['training_through']],report['early_fixed']),([r for r in rows if r['date']>lock['training_through']],report['later_fixed'])):
        if set(section)!=names:raise ValueError('Missing candidate')
        for n,v in section.items():
            expected=evaluate(split,n)
            if any(v['metrics'][k]!=value for k,value in expected.items()):raise ValueError('Metric mismatch')
            check(v['execution'],'0.05')
    for t in report['trials']:
        check(t['normal'],'0.05');check(t['stress'],'0.075')
    if lock['selected'] is not None:check(report['selected_result'],'0.05')
    stats=holdout['counts']; eligible=stats['eligible_for_frozen_replay']; minimum=stats['minimum']
    return dict(development_games=len(ids),checkpoints=len(rows),models=len(names)-1,market_baseline=1,reconciled_ledgers=count,freeze_selected=lock['selected'],independent_acceptance=dict(status='blocked_by_sample_floor' if eligible<minimum else 'eligible_for_separate_frozen_replay',eligible=eligible,minimum=minimum,additional_required=max(0,minimum-eligible),source_sha256=digest(args.holdout.read_bytes()),scores=None),orders_submitted=0)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('forecasts','lock','results','holdout','out'):p.add_argument(k,type=Path)
    a=p.parse_args();record(a.out,verify(a))
