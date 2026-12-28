"""Select research trading rules on early dates; lock before later development scoring."""
import argparse
from itertools import product
from pathlib import Path
from decimal import Decimal as D
import numpy as np
from nba_early_market_features import evaluate, sample_weight, read
from nba_executable_entry_candidate import candidate
from nba_offline_portfolio import replay
from nba_period_compare import prepare
from nba_score_time_execution_study import event_inputs
from nba_games import parse_time
from study_sources import digest, record


def metrics(rows,name):
    result=evaluate(rows,name); w=sample_weight(rows); p=np.array([r['predictions'][name] for r in rows]); y=np.array([r['y'] for r in rows]); bins=np.minimum(9,(10*p).astype(int)); ece=0.; calibration=[]
    for i in range(10):
        mask=bins==i
        if mask.any():
            pred=float(np.average(p[mask],weights=w[mask])); observed=float(np.average(y[mask],weights=w[mask])); weight=float(w[mask].sum()/w.sum());ece+=weight*abs(pred-observed);calibration.append(dict(bin=i,observations=int(mask.sum()),predicted=pred,actual=observed,weight=weight))
    return {**result,'ece':ece,'calibration':calibration}


def environment(rows,inputs,args,proto,base):
    return event_inputs([{**r,'entry_p_home':r['p_market']} for r in rows],inputs,args.archive/'summaries',proto,{**base,'execution_delay_seconds':5})[:2]


def run(rows,env,base,config,stress=False):
    name,anchor,edge,stake,sell=config; contracts,events=env
    p={f"{r['game_id']}:q{r['period']}":anchor*r['p_market']+(1-anchor)*r['predictions'][name] for r in rows}
    stream=[{**e,'entry_p_home':p[e['id']],'exit_p_home':p[e['id']]} if e['kind']=='checkpoint' else e for e in events]
    policy={**base,'entry_min_edge':edge,'single_entry_cash_cap':stake,'allow_intraday_sell':sell}
    if stress:
        policy.update(execution_delay_seconds=5,max_snapshot_depth_fraction='0.05');contracts={gid:{**c,'fee_rate':'0.075'} for gid,c in contracts.items()}
    if sell:
        doc=dict(scope='development',contracts=contracts,events=stream,planned_games=sorted(contracts),evaluated_through=max(e['at'] for e in stream));r=replay(doc,policy)['portfolio'];return dict(signals=r['counts'].get('orders',0),fills=r['counts'].get('filled_orders',0),net_profit=r['net_profit'],max_realized_drawdown=r['max_realized_drawdown'],fill_rate=r['fill_rate'],fees=r['fees'],journal=r['journal'])
    r=candidate(stream,contracts,policy,'all_periods',False);r.pop('checkpoint_decisions');return r


def utility(a,b):
    if min(a['fills'],b['fills'])<2:return D('-Infinity')
    return min(D(a['net_profit']),D(b['net_profit']))-D(1000)*max(D(a['max_realized_drawdown'] or 0),D(b['max_realized_drawdown'] or 0))


def main(args):
    source=read(args.forecasts);rows=source['predictions']; early=[r for r in rows if r['date']<='2026-10-29']; later=[r for r in rows if r['date']>'2026-10-29'];a=args.archive;proto=read(args.protocol); base={**read(Path(proto['intraday_rules'])),'execution_delay_seconds':3,'max_snapshot_depth_fraction':'0.10','entry_market_weight':'0','allow_intraday_sell':False}
    inputs=prepare(a,a/'prior.csv.gz',a/'boundaries.json',a/'books/hours',a/'pregame-quotes.json');env=environment(early,inputs,args,proto,base);names=list(rows[0]['predictions']); fixed={}
    for name in names:
        fixed[name]=dict(metrics=metrics(early,name),execution=run(early,env,base,(name,0,'0.03','10',False)))
    screen=sorted(names,key=lambda n:fixed[n]['metrics']['log_loss'])[:4];screen+= [n for n in sorted(names,key=lambda n:D(fixed[n]['execution']['net_profit']),reverse=True)[:2] if n not in screen]
    trials=[]
    for config in product(screen,(0.,.5,.75),('0.02','0.03','0.05'),('5','10'),(False,)):
        normal=run(early,env,base,config);stress=run(early,env,base,config,True);rank=utility(normal,stress);trials.append(dict(config=config,normal=normal,stress=stress,utility=None if not rank.is_finite() else str(rank)))
    ranked=sorted((t for t in trials if t['utility'] is not None),key=lambda t:D(t['utility']),reverse=True)
    for t in ranked[:3]:
        config=(*t['config'][:-1],True);normal=run(early,env,base,config);stress=run(early,env,base,config,True);rank=utility(normal,stress);trials.append(dict(config=config,normal=normal,stress=stress,utility=None if not rank.is_finite() else str(rank)))
    profitable=[t for t in trials if t['utility'] is not None and D(t['utility'])>0]
    chosen=max(profitable,key=lambda t:D(t['utility']))['config'] if profitable else None
    lock=dict(scope='Early development selection; no production change',selected=chosen,screen=screen,rule='minimum two fills in base and stress, maximize worst net profit minus 1000 times worst realized drawdown; abstain if nonpositive',training_through='2026-10-29',forecasts_sha256=digest(args.forecasts.read_bytes()),policy=base,orders_submitted=0)
    record(args.lock,lock)
    assert max(parse_time(c['settled_at']) for r in early for c in inputs[0][r['game_id']].values())<min(parse_time(p['source_at']) for g in inputs[-1] if g['game_id'] in {r['game_id'] for r in later} for p in g['checkpoints'])
    env2=environment(later,inputs,args,proto,base)
    comparison={name:dict(metrics=metrics(later,name),execution=run(later,env2,base,(name,0,'0.03','10',False))) for name in names}
    selected_result=run(later,env2,base,chosen) if chosen else dict(signals=0,fills=0,net_profit='0',max_realized_drawdown=None,reason='no development candidate passed risk-adjusted selection')
    record(args.out,dict(scope='Previously explored chronological development split; independent sample not scored',early_games=len({r['game_id'] for r in early}),early_checkpoints=len(early),later_games=len({r['game_id'] for r in later}),later_checkpoints=len(later),early_fixed=fixed,trials=trials,lock_sha256=digest(args.lock.read_bytes()),later_fixed=comparison,selected_result=selected_result,orders_submitted=0))
    print('chosen',chosen,'later',selected_result['net_profit'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('archive','forecasts','protocol','lock','out'):p.add_argument(k,type=Path)
    main(p.parse_args())
