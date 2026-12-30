"""Fixed-rule event advantage decay on archived quote windows, no holdout access."""
import argparse
from collections import Counter
from decimal import Decimal as D
from pathlib import Path
from datetime import timedelta
from nba_early_market_features import read
from nba_market_reaction_study import fixed
from nba_market_opportunity_study import risk
from nba_period_compare import prepare
from nba_score_time_execution_study import event_inputs
from nba_executable_entry_candidate import candidate
from nba_portfolio_forward import levels,unit_fee
from nba_games import parse_time
from nba_offline_portfolio import reconcile
from study_sources import digest,record

DELAYS=(1,3,5,10,20)

def run(rows,inputs,a,proto,base,weight,delay):
    p=fixed(rows,weight); points={f"{r['game_id']}:q{r['period']}":float(v) for r,v in zip(rows,p)}
    policy={**base,'execution_delay_seconds':delay}
    contracts,events,_=event_inputs([{**r,'entry_p_home':float(v)} for r,v in zip(rows,p)],inputs,a.archive/'summaries',proto,policy)
    result=candidate(events,contracts,policy,'all_periods',False); choices=result.pop('checkpoint_decisions');book={e['id']:e for e in events if e['kind']=='book'}; traces=[]
    outcomes={e['order_id']:e for e in result['journal'] if e['kind'] in ('fill','unfilled')}
    for s in result['journal']:
        if s['kind']!='signal':continue
        choice=choices[s['event_id']]['choice']; outcome=outcomes.get(s['event_id']); b=book.get(outcome.get('book_id')) if outcome else None
        fair=D(str(choice['p_home'] if choice['side']=='home' else 1-choice['p_home']));rate=D(contracts[s['game_id']]['fee_rate']); initial=D(choice['signal_ask']);arrival=None
        if b:
            ask=levels(b['asks'],False)[0][0];arrival=str(fair-ask-unit_fee(ask,rate))
        traces.append(dict(event_id=s['event_id'],signal_at=s['at'],order_arrival=s['arrival'],signal_book=s['signal_book_id'],arrival_book=b['id'] if b else None,signal_edge=str(fair-initial-unit_fee(initial,rate)),arrival_edge=arrival,outcome=outcome['kind'] if outcome else None,reason=outcome.get('reason') if outcome else None))
    ledger=reconcile(result['journal'],'1000',contracts)
    if D(ledger['ending_cash'])-D(1000)!=D(result['net_profit']):raise ValueError('Ledger mismatch')
    return dict(weight=weight,delay=delay,games=len({r['game_id'] for r in rows}),checkpoints=len(rows),traces=traces,risk=risk(result['journal'],rows),**result)

def main(a):
    rows=read(a.forecasts)['predictions']; reserved={r['game_id'] for r in read(a.holdout)['rows']}
    if reserved&{r['game_id'] for r in rows}:raise ValueError('Reserved overlap')
    proto=read(a.protocol);base={**read(Path(proto['intraday_rules'])),'execution_max_wait_seconds':8,'max_snapshot_depth_fraction':'0.10','entry_market_weight':'0','allow_intraday_sell':False}
    if proto['source_latency_seconds']+max(DELAYS)+base['execution_max_wait_seconds']>proto['archive_book_window_after_boundary_seconds']:raise ValueError('Incomplete archive horizon')
    x=a.archive;inputs=prepare(x,x/'prior.csv.gz',x/'boundaries.json',x/'books/hours',x/'pregame-quotes.json'); trials=[]
    for split,subset in [('early',[r for r in rows if r['date']<='2026-10-29']),('later',[r for r in rows if r['date']>'2026-10-29'])]:
        for w in (0,.25,.5):
            for d in DELAYS:trials.append(dict(split=split,**run(subset,inputs,a,proto,base,w,d)))
    strata=[]
    for name,subset in [(f'Q{q}',[r for r in rows if r['period']==q]) for q in (1,2,3)]+[('close',[r for r in rows if abs(r['score'][0]-r['score'][1])<=5]),('wide',[r for r in rows if abs(r['score'][0]-r['score'][1])>5])]:
        for d in DELAYS:strata.append(dict(stratum=name,**run(subset,inputs,a,proto,base,.5,d)))
    record(a.out,dict(scope='Previously explored development only; fixed recipes, no candidate selection',forecasts_sha256=digest(a.forecasts.read_bytes()),policy=base,trials=trials,strata=strata,independent_scores=None,orders_submitted=0));print('Reconciled',len(trials)+len(strata),'ledgers')
if __name__=='__main__':
    p=argparse.ArgumentParser();
    for k in ('archive','forecasts','protocol','holdout','out'):p.add_argument(k,type=Path)
    main(p.parse_args())
