"""Chronological liquidity, quarter and margin strategy grid on retired development data."""
import argparse
from itertools import product
from pathlib import Path
from decimal import Decimal as D
from nba_advantage_decay import run
from nba_early_market_features import read,evaluate
from nba_market_reaction_study import fixed
from nba_market_opportunity_study import contexts
from nba_executable_entry_candidate import qualify
from nba_period_compare import prepare
from nba_score_time_execution_study import event_inputs
from nba_portfolio_forward import levels,unit_fee
from study_sources import digest,record


def liquidity(rows,inputs,a,proto,base):
    contracts,events,_=event_inputs([{**r,'entry_p_home':float(p)} for r,p in zip(rows,fixed(rows,.5))],inputs,a.archive/'summaries',proto,base)
    output={}
    for key,(r,e,latest,fresh,reason) in contexts(rows,events,contracts,base).items():
        choice,_=qualify(latest,e,contracts[r['game_id']],base,'all_periods',False)
        if not choice:continue
        side=choice['side'];fair=D(str(choice['p_home'] if side=='home' else 1-choice['p_home']));rate=D(contracts[r['game_id']]['fee_rate']);limit=fair-D(base['entry_min_edge']);asks=levels(fresh[side]['asks'],False)
        output[key]=float(sum(p*q for p,q in asks if p+unit_fee(p,rate)<=limit))
    return output


def subset(rows,period,margin,depth,available):
    return [r for r in rows if (period=='all' or r['period']==period) and (margin=='all' or (abs(r['score'][0]-r['score'][1])<=5)==(margin=='close')) and (not depth or available.get(f"{r['game_id']}:q{r['period']}",0)>=depth)]


def measure(rows,inputs,a,proto,base,config,available):
    period,margin,depth,fraction,edge=config;policy={**base,'max_snapshot_depth_fraction':fraction,'entry_min_edge':edge};selected=subset(rows,period,margin,depth,available)
    if not selected:return None
    normal=run(selected,inputs,a,proto,policy,.5,3);stress=run(selected,inputs,a,proto,{**policy,'max_snapshot_depth_fraction':str(D(fraction)/2)},.5,10)
    metrics=evaluate([{**r,'predictions':{'p':float(p)}} for r,p in zip(selected,fixed(selected,.5))],'p')
    lower=min(normal['risk']['bootstrap_total_profit_95'][0],stress['risk']['bootstrap_total_profit_95'][0]);return dict(config=config,metrics=metrics,normal=normal,stress=stress,eligible=min(normal['fills'],stress['fills'])>=3 and lower>0,lower=lower)


def main(a):
    rows=read(a.forecasts)['predictions'];reserved={r['game_id'] for r in read(a.holdout)['rows']}
    if reserved&{r['game_id'] for r in rows}:raise ValueError('Reserved overlap')
    early=[r for r in rows if r['date']<='2026-10-29'];later=[r for r in rows if r['date']>'2026-10-29'];proto=read(a.protocol);base={**read(Path(proto['intraday_rules'])),'execution_delay_seconds':3,'execution_max_wait_seconds':8,'max_snapshot_depth_fraction':'0.10','entry_market_weight':'0','allow_intraday_sell':False,'entry_min_edge':'0.02'};x=a.archive;inputs=prepare(x,x/'prior.csv.gz',x/'boundaries.json',x/'books/hours',x/'pregame-quotes.json')
    available=liquidity(early,inputs,a,proto,base);grid=list(product(('all',1,2,3),('all','close','wide'),(0,50,100),('0.05','0.10','0.25'),('0.02','0.03')));trials=[]
    for config in grid:
        result=measure(early,inputs,a,proto,base,config,available)
        if result:trials.append(result)
    qualified=[t for t in trials if t['eligible']];choice=max(qualified,key=lambda t:t['lower'])['config'] if qualified else None
    lock=dict(scope='Previously explored early development only',selected=choice,rule='At least 3 fills and positive game bootstrap lower bound in both scenarios',planned=len(grid),tested=len(trials),orders_submitted=0);record(a.lock,lock)
    available_later=liquidity(later,inputs,a,proto,base);baseline=measure(later,inputs,a,proto,base,('all','all',0,'0.10','0.03'),available_later);result=measure(later,inputs,a,proto,base,choice,available_later) if choice else None
    record(a.out,dict(scope=lock['scope'],lock_sha256=digest(a.lock.read_bytes()),forecasts_sha256=digest(a.forecasts.read_bytes()),early_liquidity=available,later_liquidity=available_later,trials=trials,later_baseline=baseline,later_selected=result,independent_scores=None,orders_submitted=0));print('planned',len(grid),'tested',len(trials),'selected',choice)
if __name__=='__main__':
    p=argparse.ArgumentParser();
    for k in ('archive','forecasts','protocol','holdout','lock','out'):p.add_argument(k,type=Path)
    main(p.parse_args())
