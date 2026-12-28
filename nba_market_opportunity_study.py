"""Early-only residual, execution and net-value models on native historical order books."""
import argparse
from collections import defaultdict, Counter
from datetime import timedelta
from decimal import Decimal as D
from itertools import product
from pathlib import Path

import numpy as np
from scipy.special import expit, logit
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from lightgbm import LGBMRegressor
from threadpoolctl import threadpool_limits

from nba_early_market_features import evaluate, fit, read, sample_weight
from nba_executable_entry_candidate import candidate, checked_books, qualify
from nba_offline_portfolio import replay, reconcile
from nba_period_compare import prepare
from nba_portfolio_forward import levels, unit_fee
from nba_score_time_execution_study import event_inputs
from nba_games import parse_time
from study_sources import digest, record

CUTOFF='2026-10-29'
EXPERTS=('logistic','probit','player_hierarchy','gru')
RESIDUALS=('market','offset','lightgbm','catboost','mlp')
STAKES=('5','10','20','50')
SCENARIOS=((1,'0.05','0.10'),(3,'0.05','0.10'),(5,'0.075','0.05'),(10,'0.10','0.025'))
SEED=2711


def features(row):
    p=row['p_market']; q=row['period']; margin=row['score'][0]-row['score'][1]
    probs=np.array([row['predictions'][k] for k in EXPERTS])
    return [logit(np.clip(p,1e-6,1-1e-6)),q,margin/np.sqrt(12*(4-q)),float(probs.mean()-p),float(probs.std())]


def residual(method,train,test):
    if method=='market':return np.array([r['p_market'] for r in test])
    a=[{**r,'features':features(r)} for r in train]; b=[{**r,'features':features(r)} for r in test]
    if method=='offset':return fit(a,b,tuple(range(len(a[0]['features']))))[0]
    x=np.array([r['features'] for r in a]); z=np.array([r['features'] for r in b]); base=np.array([r['p_market'] for r in b]); y=np.array([r['y']-r['p_market'] for r in a]);w=sample_weight(a)
    if method=='lightgbm':m=LGBMRegressor(n_estimators=35,max_depth=2,num_leaves=4,min_child_samples=5,learning_rate=.03,verbosity=-1,n_jobs=1,random_state=SEED);m.fit(x,y,sample_weight=w)
    elif method=='catboost':
        from catboost import CatBoostRegressor
        m=CatBoostRegressor(iterations=40,depth=2,learning_rate=.03,thread_count=1,verbose=False,random_seed=SEED,allow_writing_files=False);m.fit(x,y,sample_weight=w)
    else:
        m=make_pipeline(StandardScaler(),MLPRegressor(hidden_layer_sizes=(8,),alpha=1.,max_iter=300,random_state=SEED));m.fit(x,y)
    return np.clip(base+m.predict(z),.005,.995)


def key(r):return f"{r['game_id']}:q{r['period']}"


def contexts(rows,events,contracts,policy):
    by_id={key(r):r for r in rows}; latest={}; out={}; priority={'book':0,'checkpoint':1,'settlement':2}
    for e in sorted(events,key=lambda r:(parse_time(r['at']),priority[r['kind']],r['id'])):
        if e['kind']=='book':
            previous=latest.get(e['token']); bids,asks=levels(e['bids'],True),levels(e['asks'],False)
            if previous and parse_time(e['source_at'])<parse_time(previous['source_at']): latest[e['token']]={**e,'open':False,'source_at':previous['source_at']}
            else:latest[e['token']]={**e,'open':e['open'] and bool(bids and asks and bids[0][0]<asks[0][0])}
        elif e['kind']=='checkpoint':
            fresh,reason=checked_books(latest,e,contracts[e['game_id']],policy,False)
            out[e['id']]=(by_id[e['id']],e,dict(latest),fresh,reason)
    return out


def opportunity(row,event,side,book,limit,stake,delay,fee,depth):
    bids,asks=levels(book['bids'],True),levels(book['asks'],False);ask=asks[0][0];bid=bids[0][0]; sign=1 if side=='home' else -1
    probs=[row['predictions'][k] if side=='home' else 1-row['predictions'][k] for k in EXPERTS]
    current=row['p_market'] if side=='home' else 1-row['p_market']; cost=ask+unit_fee(ask,D(fee))
    executable=sum(float(q*p) for p,q in asks if p+unit_fee(p,D(fee))<=limit)*float(depth)
    return [current,*probs,float(np.std(probs)),row['period'],sign*(row['score'][0]-row['score'][1]),float(ask),float(ask-bid),float(limit-cost),float(np.log1p(executable)),(parse_time(event['at'])-parse_time(book['source_at'])).total_seconds(),float(stake),delay,float(fee),float(depth)]


def policy_for(base,stake,delay,fee,depth,edge='0.01',sell=None,kelly=None):
    p={**base,'single_entry_cash_cap':stake,'single_game_open_cost_cap':stake,'aggregate_open_cost_cap':str(max(D(30),D(stake)*3)),'execution_delay_seconds':delay,'max_snapshot_depth_fraction':depth,'entry_min_edge':edge,'allow_intraday_sell':sell is not None,'research_dynamic_risk':True}
    if sell is not None:p['exit_min_bid_above_model']=sell
    if kelly is not None:p['research_kelly_fraction']=kelly
    return p


def probes(rows,env,base):
    contracts,events=env;ctx=contexts(rows,events,contracts,base);by_game=defaultdict(list)
    for e in events:
        if e['kind']!='checkpoint':by_game[e['game_id']].append(e)
    output=[];gaps=Counter()
    for row,event,latest,fresh,reason in ctx.values():
        if reason:gaps[reason]+=1;continue
        gid=row['game_id']; original=contracts[gid]
        for side,book in fresh.items():
            ask=levels(book['asks'],False)[0][0]
            for (delay,fee,depth),stake,buffer in product(SCENARIOS,STAKES,('0.005','0.025','0.055')):
                limit=ask+unit_fee(ask,D(fee))+D(buffer);fair=limit+D('.01')
                if fair>=1:continue
                p=policy_for(base,stake,delay,fee,depth);contract={**original,'fee_rate':fee};point={**event,'entry_p_home':str(fair if side=='home' else 1-fair)}
                choice,why=qualify(latest,point,contract,p,'all_periods',False)
                if not choice or choice['side']!=side:gaps[why if not choice else 'other_side_preferred']+=1;continue
                r=candidate(by_game[gid]+[point],{gid:contract},p,'all_periods',False)
                if r['signals']!=1:raise ValueError('Probe did not produce one verified order')
                fills=[e for e in r['journal'] if e['kind']=='fill']; spend=sum((D(e['gross'])+D(e['fees']) for e in fills),D(0));
                output.append(dict(game_id=gid,date=row['date'],period=row['period'],side=side,features=opportunity(row,event,side,book,limit,stake,delay,fee,depth),filled=int(bool(fills)),fill_fraction=float(spend/D(stake)),net_return=float(D(r['net_profit'])/D(stake)),signal_book=book['id'],arrival_book=fills[0]['book_id'] if fills else None,unfilled_reason=next((e['reason'] for e in r['journal'] if e['kind']=='unfilled'),None)))
    return output,dict(gaps)


def fit_opportunity(train,kind,method):
    x=np.array([r['features'] for r in train]); y=np.array([r['filled' if kind=='fill' else 'net_return'] for r in train]);w=sample_weight(train)
    if kind=='fill':
        if len(set(y))<2:m=DummyClassifier(strategy='prior');m.fit(x,y,sample_weight=w);return m
        if method=='linear':m=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=300));m.fit(x,y,logisticregression__sample_weight=w)
        else:m=RandomForestClassifier(n_estimators=60,max_depth=3,min_samples_leaf=20,random_state=SEED,n_jobs=1);m.fit(x,y,sample_weight=w)
    elif method=='linear':m=make_pipeline(StandardScaler(),Ridge(alpha=25.));m.fit(x,y,ridge__sample_weight=w)
    else:m=RandomForestRegressor(n_estimators=60,max_depth=3,min_samples_leaf=20,random_state=SEED,n_jobs=1);m.fit(x,y,sample_weight=w)
    return m


def predict_opportunity(m,x,kind):
    if not len(x):return np.array([])
    if kind=='value':return m.predict(x)
    if 1 not in m.classes_:return np.zeros(len(x))
    return m.predict_proba(x)[:,list(m.classes_).index(1)]


def risk(journal,rows):
    by_game=defaultdict(float); dates={r['game_id']:r['date'] for r in rows}; daily=defaultdict(float)
    for e in journal:
        if e['kind']=='fill':by_game[e['game_id']]+=float(D(e['gross'])*(-1 if e['side']=='buy' else 1)-D(e['fees']))
        elif e['kind']=='settlement':by_game[e['game_id']]+=float(D(e['shares'])*D(e['payout']))
    values=np.array([by_game[g] for g in sorted(dates)]); positive=values[values>0].sum();negative=-values[values<0].sum()
    for g,d in dates.items():daily[d]+=by_game[g]/1000
    returns=np.array([daily[d] for d in sorted(daily)]);sd=returns.std(ddof=1) if len(returns)>1 else 0; downside=np.sqrt(np.mean(np.minimum(0,returns)**2))
    rng=np.random.default_rng(SEED); boot=values[rng.integers(len(values),size=(2000,len(values)))].sum(1); tail=max(1,int(np.ceil(.05*len(values))))
    return dict(profit_factor=float(positive/negative) if negative>0 else None,sharpe_daily=float(returns.mean()/sd) if sd>0 else None,sortino_daily=float(returns.mean()/downside) if downside>0 else None,expected_shortfall_game_usd=float(np.sort(values)[:tail].mean()),bootstrap_total_profit_95=np.quantile(boot,[.025,.975]).tolist(),game_profit={g:by_game[g] for g in sorted(dates)},daily_returns=dict(daily))


def strategy(rows,env,base,forecasts,models,config,stress=False):
    contracts,events=env;edge,stake,gate,anchor,delay,kelly,exit_edge=config;fee,depth='0.05','0.10'
    if stress:delay=max(delay,5);fee,depth=('0.10','0.025') if delay==10 else ('0.075','0.05')
    contracts={gid:{**c,'fee_rate':fee} for gid,c in contracts.items()};policy=policy_for(base,stake,delay,fee,depth,edge,exit_edge,kelly);ctx=contexts(rows,events,contracts,policy); updated={}; gates=Counter(); candidates=[]
    for id,(row,event,latest,fresh,reason) in ctx.items():
        fair=(1-anchor)*forecasts[id]+anchor*row['p_market']; point={**event,'entry_p_home':fair,'exit_p_home':fair,'research_entry_allowed':False};updated[id]=point
        choice,reason=qualify(latest,point,contracts[row['game_id']],policy,'all_periods',False)
        if not choice:gates[reason]+=1;continue
        side=choice['side'];limit=D(str(fair if side=='home' else 1-fair))-D(edge);x=opportunity(row,event,side,fresh[side],limit,stake,delay,fee,depth);candidates.append((id,row['date'],x))
    for day in sorted({x[1] for x in candidates}):
        subset=[x for x in candidates if x[1]==day]; matrix=np.array([x[2] for x in subset]);fill=predict_opportunity(models[day][0],matrix,'fill');value=predict_opportunity(models[day][1],matrix,'value')
        for (id,_,_),p,v in zip(subset,fill,value):
            allowed=gate=='none' or (p>=.5 and (gate=='fill' or v>=0));updated[id]['research_entry_allowed']=bool(allowed);gates['admitted' if allowed else 'opportunity_gate']+=1
    stream=[updated[e['id']] if e['kind']=='checkpoint' else e for e in events]
    doc=dict(scope='real native-book development replay',contracts=contracts,events=stream,planned_games=sorted(contracts),evaluated_through=max(e['at'] for e in events));report=replay(doc,policy)['portfolio']
    rec=reconcile(report['journal'],'1000',contracts)
    if D(rec['ending_cash'])-D(1000)!=D(report['net_profit']):raise ValueError('Reconciliation failed')
    return dict(net_profit=report['net_profit'],max_realized_drawdown=report['max_realized_drawdown'],fills=report['counts'].get('buy_fills',0),sell_fills=report['counts'].get('sell_fills',0),signals=report['counts'].get('orders',0),fill_rate=report['fill_rate'],fees=report['fees'],gates=dict(gates),risk=risk(report['journal'],rows),journal=report['journal'])


def utility(a,b):
    if min(a['fills'],b['fills'])<2:return None
    return float(min(D(a['net_profit']),D(b['net_profit']))-D(1000)*max(D(a['max_realized_drawdown'] or 0),D(b['max_realized_drawdown'] or 0)))


def environment(rows,inputs,args,proto,base):
    return event_inputs([{**r,'entry_p_home':r['p_market']} for r in rows],inputs,args.archive/'summaries',proto,{**base,'execution_delay_seconds':10})[:2]


def main(args):
    source=read(args.forecasts);rows=source['predictions'];early=[r for r in rows if r['date']<=CUTOFF];later=[r for r in rows if r['date']>CUTOFF];a=args.archive;proto=read(args.protocol);base={**read(Path(proto['intraday_rules'])),'execution_delay_seconds':3,'max_snapshot_depth_fraction':'0.10','entry_market_weight':'0','allow_intraday_sell':False}
    inputs=prepare(a,a/'prior.csv.gz',a/'boundaries.json',a/'books/hours',a/'pregame-quotes.json')
    env=environment(rows,inputs,args,proto,base);probe,gaps=probes(rows,env,base); record(args.probes,dict(scope='Independent hypothetical single-order labels; never portfolio earnings',gaps=gaps,rows=probe,orders_submitted=0));print('probe labels',len(probe),flush=True)
    early_probe=[p for p in probe if p['date']<=CUTOFF];late_probe=[p for p in probe if p['date']>CUTOFF]
    days=sorted({r['date'] for r in early})[1:]; val=[r for r in early if r['date'] in days]; residual_scores={}; prequential={}; op_scores={}; fitted_by_day={}
    for name in RESIDUALS:
        result=[]
        for day in days:
            train=[r for r in early if r['date']<day];test=[r for r in val if r['date']==day];p=residual(name,train,test)
            result.extend({**r,'predictions':{'value':float(v)}} for r,v in zip(test,p))
        residual_scores[name]=evaluate(result,'value');prequential[name]={key(r):r['predictions']['value'] for r in result}
    selected_residual=min(RESIDUALS,key=lambda n:residual_scores[n]['log_loss'])
    for kind,methods in (('fill',('linear','forest')),('value',('linear','forest'))):
        for method in methods:
            yy=[];pp=[];ww=[]
            for day in days:
                train=[r for r in early_probe if r['date']<day];test=[r for r in early_probe if r['date']==day];m=fit_opportunity(train,kind,method);p=predict_opportunity(m,np.array([r['features'] for r in test]),kind);yy.extend(r['filled' if kind=='fill' else 'net_return'] for r in test);pp.extend(p);ww.extend(sample_weight(test))
            error=np.array(yy)-np.array(pp);op_scores[f'{kind}_{method}']=float(np.average(error**2 if kind=='fill' else abs(error),weights=ww))
    fill_name=min(('linear','forest'),key=lambda n:op_scores[f'fill_{n}']);value_name=min(('linear','forest'),key=lambda n:op_scores[f'value_{n}'])
    for day in days:
        train=[r for r in early_probe if r['date']<day];fitted_by_day[day]=(fit_opportunity(train,'fill',fill_name),fit_opportunity(train,'value',value_name))
    forecast=prequential[selected_residual]; dev_env=environment(val,inputs,args,proto,base);trials=[]
    def test_config(config):
        normal=strategy(val,dev_env,base,forecast,fitted_by_day,config);stress=strategy(val,dev_env,base,forecast,fitted_by_day,config,True);trials.append(dict(config=config,normal=normal,stress=stress,utility=utility(normal,stress)))
    for edge,stake,gate in product(('0.01','0.02','0.03','0.05','0.08'),STAKES,('none','fill','both')):test_config((edge,stake,gate,0.,3,None,None))
    ranked=sorted((t for t in trials if t['utility'] is not None),key=lambda t:t['utility'],reverse=True)
    seeds=ranked[:2] or trials[:1]
    for t in seeds:
        edge,stake,gate,*_=t['config']
        for delay,kelly,exit_edge,anchor in product((1,3,5,10),(None,'0.1','0.25','0.5'),(None,'0.01','0.03','0.05'),(0.,)):
            config=(edge,stake,gate,anchor,delay,kelly,exit_edge)
            if not any(x['config']==config for x in trials):test_config(config)
        for anchor in (.5,.75):test_config((edge,stake,gate,anchor,3,None,None))
    eligible=[t for t in trials if t['utility'] is not None and t['utility']>0];chosen=max(eligible,key=lambda t:t['utility'])['config'] if eligible else None
    lock=dict(scope='Prequential development selection only',residual=selected_residual,execution=fill_name,value=value_name,selected=chosen,training_through=CUTOFF,rule='Positive worst-case net profit minus $1000 times worst settlement drawdown; minimum 2 buys in both scenarios; otherwise abstain',residual_validation=residual_scores,opportunity_validation=op_scores,forecasts_sha256=digest(args.forecasts.read_bytes()),probes_sha256=digest(args.probes.read_bytes()),orders_submitted=0);record(args.lock,lock)
    if max(parse_time(c['settled_at']) for r in early for c in inputs[0][r['game_id']].values())>=min(parse_time(e['at']) for e in env[1] if e['kind']=='checkpoint' and e['game_id'] in {r['game_id'] for r in later}):raise ValueError('Settlement overlaps later decision')
    later_metrics={};later_predictions={}
    for name in RESIDUALS:
        p=residual(name,early,later);later_metrics[name]=evaluate([{**r,'predictions':{'value':float(v)}} for r,v in zip(later,p)],'value');later_predictions[name]={key(r):float(v) for r,v in zip(later,p)}
    fm=fit_opportunity(early_probe,'fill',fill_name);vm=fit_opportunity(early_probe,'value',value_name);matrix=np.array([r['features'] for r in late_probe]);fill=predict_opportunity(fm,matrix,'fill');value=predict_opportunity(vm,matrix,'value');w=sample_weight(late_probe);fy=np.array([r['filled'] for r in late_probe]);vy=np.array([r['net_return'] for r in late_probe]);op_later=dict(fill_brier=float(np.average((fy-fill)**2,weights=w)),fill_rate=float(np.average(fy,weights=w)),value_mae=float(np.average(abs(vy-value),weights=w)),value_zero_mae=float(np.average(abs(vy),weights=w)),fill_constant_brier=float(np.average((fy-np.average([r['filled'] for r in early_probe],weights=sample_weight(early_probe)))**2,weights=w)))
    later_env=environment(later,inputs,args,proto,base);fitted={r['date']:(fm,vm) for r in later};comp={}
    for name,gate in (('market','none'),(selected_residual,'none'),(selected_residual,'fill'),(selected_residual,'both')):comp[f'{name}:{gate}']=strategy(later,later_env,base,later_predictions[name],fitted,('0.03','10',gate,0.,3,None,None))
    selected_result=strategy(later,later_env,base,later_predictions[selected_residual],fitted,chosen) if chosen else dict(net_profit='0',fills=0,reason='no positive risk-adjusted development candidate')
    record(args.out,dict(scope='Retired early-market development, not independent acceptance',early_games=len({r['game_id'] for r in early}),validation_games=len({r['game_id'] for r in val}),later_games=len({r['game_id'] for r in later}),probe_counts=dict(early=len(early_probe),later=len(late_probe)),lock_sha256=digest(args.lock.read_bytes()),trials=trials,later_residual_metrics=later_metrics,later_opportunity_metrics=op_later,later_comparison=comp,selected_result=selected_result,orders_submitted=0));print('selected',chosen,'later',selected_result['net_profit'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('archive','forecasts','protocol','probes','lock','out'):p.add_argument(k,type=Path)
    with threadpool_limits(limits=1):main(p.parse_args())
