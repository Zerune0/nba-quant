"""Audit realized losses and freeze a conservative opportunity screen on earlier games."""
import argparse
from collections import defaultdict
from decimal import Decimal as D
from itertools import product
from pathlib import Path
import numpy as np
from nba_early_market_features import read,sample_weight
from nba_market_opportunity_study import fit_opportunity,predict_opportunity,environment,contexts,opportunity,risk
from nba_market_reaction_study import fixed
from nba_period_compare import prepare
from nba_executable_entry_candidate import candidate,qualify
from nba_portfolio_forward import levels,unit_fee
from nba_offline_portfolio import reconcile
from study_sources import digest,record


def attribution(result,books,edge):
    signals={r['event_id']:r for r in result['journal'] if r['kind']=='signal'};settled={r['game_id']:D(r['payout']) for r in result['journal'] if r['kind']=='settlement'};rows=[]
    for f in result['journal']:
        if f['kind']!='fill':continue
        if f['side']!='buy':raise ValueError('Entry-only attribution required')
        s=signals[f['order_id']];b=books[s['signal_book_id']];a=books[f['book_id']]
        if b['token']!=s['token'] or a['token']!=s['token']:raise ValueError('Token mismatch')
        q,g,fee=(D(f[k]) for k in ('shares','gross','fees'));ask=levels(b['asks'],False)[0][0];mid=(ask+levels(b['bids'],True)[0][0])/2;arr=levels(a['asks'],False)[0][0];fair=D(s['limit'])+D(edge);paid=settled[f['game_id']]
        terms=dict(model_edge=q*(fair-mid),outcome_surprise=q*(paid-fair),spread=-q*(ask-mid),delay=-q*(arr-ask),depth=-(g-q*arr),fees=-fee);net=q*paid-g-fee
        if abs(sum(terms.values())-net)>D('1e-15'):raise ValueError('Loss decomposition mismatch')
        rows.append(dict(game_id=f['game_id'],order_id=f['order_id'],probability=str(fair),signal_ask=str(ask),payout=str(paid),net=str(net),**{k:str(v) for k,v in terms.items()}))
    totals={k:str(sum(D(r[k]) for r in rows)) for k in ('net','model_edge','outcome_surprise','spread','delay','depth','fees')}
    if abs(D(totals['net'])-D(result['net_profit']))>D('1e-15'):raise ValueError('Ledger mismatch')
    return dict(rows=rows,totals=totals)


def trial(rows,env,policy,predictions,models,config,stress=False):
    contracts,events=env;price_band,period,margin,min_ev=config; policy={**policy,'execution_delay_seconds':10 if stress else 3,'max_snapshot_depth_fraction':'0.05' if stress else '0.10'};ctx=contexts(rows,events,contracts,policy);admitted=set();screen=[]
    for id,(r,e,latest,fresh,reason) in ctx.items():
        p=predictions[id];point={**e,'entry_p_home':p};choice,_=qualify(latest,point,contracts[r['game_id']],policy,'all_periods',False)
        if not choice:continue
        side=choice['side'];ask=float(choice['signal_ask']);fair=D(str(p if side=='home' else 1-p));limit=fair-D(policy['entry_min_edge']);x=opportunity(r,e,side,fresh[side],limit,'10',policy['execution_delay_seconds'],contracts[r['game_id']]['fee_rate'],policy['max_snapshot_depth_fraction']);estimated=float(predict_opportunity(models[r['date']],np.array([x]),'value')[0]);close=abs(r['score'][0]-r['score'][1])<=5
        allow=(price_band=='all' or (ask<.5)==(price_band=='low')) and (period=='all' or r['period']==period) and (margin=='all' or close==(margin=='close')) and (min_ev is None or estimated>=min_ev)
        if allow:admitted.add(id)
        screen.append(dict(id=id,ask=ask,estimated_net_return=estimated,admitted=allow))
    stream=[{**e,'entry_p_home':predictions[e['id']]} if e['kind']=='checkpoint' else e for e in events if e['kind']!='checkpoint' or e['id'] in admitted];result=candidate(stream,contracts,policy,'all_periods',False);result.pop('checkpoint_decisions');ledger=reconcile(result['journal'],'1000',contracts)
    if D(ledger['ending_cash'])-D(1000)!=D(result['net_profit']):raise ValueError('Cash mismatch')
    return dict(screen=screen,risk=risk(result['journal'],rows),**result)


def main(a):
    rows=read(a.forecasts)['predictions'];reserved={r['game_id'] for r in read(a.holdout)['rows']}
    if reserved&{r['game_id'] for r in rows}:raise ValueError('Reserved overlap')
    x=a.archive;proto=read(a.protocol);policy={**read(Path(proto['intraday_rules'])),'execution_delay_seconds':3,'execution_max_wait_seconds':8,'max_snapshot_depth_fraction':'0.10','single_entry_cash_cap':'10','entry_market_weight':'0','allow_intraday_sell':False};inputs=prepare(x,x/'prior.csv.gz',x/'boundaries.json',x/'books/hours',x/'pregame-quotes.json');env=environment(rows,inputs,a,proto,policy);books={e['id']:e for e in env[1] if e['kind']=='book'}
    history=read(a.previous); old=history['selected_result'];loss=attribution(old,books,'0.08')
    probes=read(a.probes)['rows'];early=[r for r in rows if r['date']<='2026-10-29'];later=[r for r in rows if r['date']>'2026-10-29'];days=sorted({r['date'] for r in early})[1:];val=[r for r in early if r['date'] in days];models={d:fit_opportunity([r for r in probes if r['date']<d],'value','linear') for d in days};dev=environment(val,inputs,a,proto,policy);p={f"{r['game_id']}:q{r['period']}":float(v) for r,v in zip(val,fixed(val,.5))};trials=[]
    for c in product(('all','low','high'),('all',1,2,3),('all','close','wide'),(None,0.,.05)):
        normal=trial(val,dev,policy,p,models,c);stress=trial(val,dev,policy,p,models,c,True);lower=min(normal['risk']['bootstrap_total_profit_95'][0],stress['risk']['bootstrap_total_profit_95'][0]);trials.append(dict(config=c,normal=normal,stress=stress,lower=lower,eligible=lower>0 and min(normal['fills'],stress['fills'])>=3))
    eligible=[t for t in trials if t['eligible']];chosen=max(eligible,key=lambda t:t['lower'])['config'] if eligible else None;record(a.lock,dict(selected=chosen,training_through='2026-10-29',rule='positive game-bootstrap lower bound in both scenarios and at least three fills',orders_submitted=0))
    lm=fit_opportunity([r for r in probes if r['date']<='2026-10-29'],'value','linear');late_env=environment(later,inputs,a,proto,policy);lp={f"{r['game_id']}:q{r['period']}":float(v) for r,v in zip(later,fixed(later,.5))};lm={r['date']:lm for r in later};base=trial(later,late_env,policy,lp,lm,('all','all','all',None));filtered=trial(later,late_env,policy,lp,lm,('all','all','all',0.));result=trial(later,late_env,policy,lp,lm,chosen) if chosen else None
    record(a.out,dict(scope='Retired development only',loss_attribution=loss,early_trials=trials,lock_sha256=digest(a.lock.read_bytes()),later_baseline=base,later_ev_filter=filtered,later_selected=result,independent_scores=None,orders_submitted=0));print('Trials',len(trials),'selected',chosen,'loss',loss['totals'])
if __name__=='__main__':
    p=argparse.ArgumentParser();
    for k in ('archive','forecasts','protocol','holdout','previous','probes','lock','out'):p.add_argument(k,type=Path)
    main(p.parse_args())
