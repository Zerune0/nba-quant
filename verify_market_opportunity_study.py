"""Audit market-opportunity studies and retain the independent release gate."""
import argparse
from decimal import Decimal as D
from pathlib import Path
from nba_early_market_features import read
from nba_offline_portfolio import reconcile
from study_sources import digest, record


def verify(a):
    forecasts=read(a.forecasts);probes=read(a.probes);lock=read(a.lock);result=read(a.results);holdout=read(a.holdout);platform=read(a.platform);robust=read(a.robustness);rl=read(a.robustness_lock)
    if lock['forecasts_sha256']!=digest(a.forecasts.read_bytes()) or lock['probes_sha256']!=digest(a.probes.read_bytes()) or result['lock_sha256']!=digest(a.lock.read_bytes()) or robust['lock_sha256']!=digest(a.robustness_lock.read_bytes()) or rl['probes_sha256']!=digest(a.probes.read_bytes()):raise ValueError('Receipt hash mismatch')
    ids={r['game_id'] for r in forecasts['predictions']};reserved={r['game_id'] for r in holdout['rows']}
    if ids&reserved or {r['game_id'] for r in probes['rows']}-ids:raise ValueError('Reserved game or unknown probe')
    for row in probes['rows']:
        if not 0<=row['fill_fraction']<=1 or bool(row['filled'])!=bool(row['arrival_book']) or (not row['filled'] and row['net_return']!=0):raise ValueError('Invalid probe label')
    count=0
    def check(r,fee):
        nonlocal count
        journal=r['journal']; contracts={e['game_id']:{'fee_rate':fee} for e in journal}; ledger=reconcile(journal,'1000',contracts)
        if D(ledger['ending_cash'])-D(1000)!=D(r['net_profit']) or D(ledger['fees'])!=D(r['fees']):raise ValueError('Ledger mismatch')
        if abs(sum(r['risk']['game_profit'].values())-float(r['net_profit']))>1e-7:raise ValueError('Game profit attribution mismatch')
        count+=1
    for trial in result['trials']:
        check(trial['normal'],'0.05');check(trial['stress'],'0.10' if trial['config'][4]==10 else '0.075')
    for r in result['later_comparison'].values():check(r,'0.05')
    selected=result['selected_result'];picked=lock['selected']
    if picked is not None:check(selected,'0.05')
    capacity=holdout['counts'];profit=float(selected['net_profit']); pf=selected.get('risk',{}).get('profit_factor'); ci=selected.get('risk',{}).get('bootstrap_total_profit_95')
    return dict(reconciled_ledgers=count,development_games=len(ids),probe_labels=len(probes['rows']),independent=dict(eligible=capacity['eligible_for_frozen_replay'],minimum=capacity['minimum'],scores=None,status='blocked_by_sample_floor' if capacity['eligible_for_frozen_replay']<capacity['minimum'] else 'requires_separate_frozen_evaluation',source_sha256=digest(a.holdout.read_bytes())),candidate_acceptance=dict(status='rejected' if profit<=0 or pf is None or pf<=1.2 or ci is None or ci[0]<=0 else 'requires_independent_validation',later_net_profit=profit,profit_factor=pf,bootstrap_interval=ci,production_selection=None),platform=dict(http_status=platform.get('http_status'),depth_execution_verified=platform['depth_execution_verified']),orders_submitted=0)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('forecasts','probes','lock','results','holdout','platform','robustness_lock','robustness','out'):p.add_argument(k,type=Path)
    a=p.parse_args();record(a.out,verify(a))
