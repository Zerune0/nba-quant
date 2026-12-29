"""Archived boundary reaction and chronological state-adaptive market fusion."""
import argparse
from collections import defaultdict, Counter
from datetime import timedelta
from pathlib import Path
from decimal import Decimal as D
import numpy as np
from scipy.special import expit,logit
from scipy.optimize import minimize
from nba_early_market_features import read,evaluate,sample_weight
from nba_market_opportunity_study import contexts,environment,risk,CUTOFF
from nba_executable_entry_candidate import candidate
from nba_period_compare import prepare
from nba_portfolio_forward import levels
from nba_games import parse_time
from study_sources import digest,record

EXPERTS=('logistic','probit','player_hierarchy','gru','tcn','mixture_of_experts')
HORIZONS=(0,1,3,5,10,20)


def quote_at(books,when,after=None):
    # A later-received or stale/reversed quote is never carried retrospectively.
    last=None
    for b in sorted(books,key=lambda b:(parse_time(b['at']),b['id'])):
        at=parse_time(b['at']); source=parse_time(b['source_at'])
        if at>=when:break
        if last and source<parse_time(last['source_at']):
            last={**b,'open':False,'source_at':last['source_at']};continue
        last=b
    if not last or not last['open']:return None
    source=parse_time(last['source_at']);received=parse_time(last['at'])
    if not timedelta(0)<=when-source<=timedelta(seconds=15) or not timedelta(0)<=when-received<=timedelta(seconds=15) or (after is not None and source<after):return None
    bids,asks=levels(last['bids'],True),levels(last['asks'],False)
    if not bids or not asks or bids[0][0]>=asks[0][0]:return None
    return dict(mid=float((bids[0][0]+asks[0][0])/2),spread=float(asks[0][0]-bids[0][0]),bid=float(bids[0][0]),ask=float(asks[0][0]),book_id=last['id'],received=last['at'],source=last['source_at'])


def reaction(rows,env,inputs,proto):
    contracts,events=env; grouped=defaultdict(list);points={}
    for e in events:
        if e['kind']=='book':grouped[e['token']].append(e)
        elif e['kind']=='checkpoint':points[e['id']]=e
    boundaries={r['game_id']:r for r in inputs[-1]};out=[]
    for r in rows:
        gid=r['game_id'];q=r['period'];point=next(p for p in boundaries[gid]['checkpoints'] if p['period']==q);origin=parse_time(point['source_at']); decision=parse_time(points[f'{gid}:q{q}']['at']);end=parse_time(point['next_period_source_at'])
        # Keep the same native outcome token for the complete path.
        for side,token in contracts[gid]['tokens'].items():
            series=grouped[token];pre=quote_at(series,origin)
            if pre is None:continue
            decision_quote=quote_at(series,decision)
            path={str(h):quote_at(series,origin+timedelta(seconds=h),origin) if origin+timedelta(seconds=h)<end else None for h in HORIZONS if h>0}
            out.append(dict(game_id=gid,date=r['date'],period=q,side=side,event_at=origin.isoformat(),decision_at=decision.isoformat(),pre=pre,decision=decision_quote,path=path))
    return out


def event_reactions(rows,env,inputs,archive):
    contracts,events=env;grouped=defaultdict(list); receipts={r['game_id']:r for r in inputs[-1]};out=[];seen=set()
    for e in events:
        if e['kind']=='book':grouped[e['token']].append(e)
    for gid in sorted({r['game_id'] for r in rows}):
        raw=(archive/'summaries'/f'{gid}.json').read_bytes()
        if digest(raw)!=receipts[gid]['sha256']:raise ValueError('Event source hash mismatch')
        import json
        plays=json.loads(raw)['plays']; tagged=[]
        for p in plays:
            if not p.get('wallclock'):continue
            text=p.get('type',{}).get('text','').lower(); kind='scoring' if p.get('scoringPlay') else 'substitution' if 'substitution' in text else 'timeout' if 'timeout' in text else None
            if kind:tagged.append((parse_time(p['wallclock']),str(p.get('id')),kind))
        for when,event_id,kind in tagged:
            for side,token in contracts[gid]['tokens'].items():
                k=(gid,event_id,side)
                if k in seen:continue
                series=grouped[token];pre=quote_at(series,when);post=quote_at(series,when+timedelta(seconds=5),when)
                if pre is None or post is None:continue
                seen.add(k);out.append(dict(game_id=gid,event_id=event_id,kind=kind,side=side,event_at=when.isoformat(),pre=pre,post_5s=post,other_tagged_events_in_5s=sum(when<=t<when+timedelta(seconds=5) and id!=event_id for t,id,_ in tagged)))
    return out


def adaptive(train,test,penalty):
    def matrix(rows):
        market=np.array([r['p_market'] for r in rows]);base=logit(np.clip(market,.005,.995));experts=np.array([[r['predictions'][k] for k in EXPERTS] for r in rows]);delta=logit(np.clip(experts,.005,.995))-base[:,None];close=np.array([abs(r['score'][0]-r['score'][1])<=5 for r in rows]);late=np.array([r['period']==3 for r in rows]);return base,np.column_stack((delta,delta*close[:,None],delta*late[:,None]))
    base,x=matrix(train);b,z=matrix(test);y=np.array([r['y'] for r in train]);w=sample_weight(train);prior=np.r_[np.full(len(EXPERTS),.25/len(EXPERTS)),np.zeros(2*len(EXPERTS))]
    def f(beta):
        pred=base+x@beta; return np.sum(w*(np.logaddexp(0,pred)-y*pred))+.5*penalty*np.sum((beta-prior)**2),x.T@(w*(expit(pred)-y))+penalty*(beta-prior)
    fit=minimize(f,prior,jac=True,method='L-BFGS-B');return expit(b+z@fit.x),fit.x.tolist()


def fixed(rows,w):
    p=np.array([r['p_market'] for r in rows]);expert=np.array([np.mean([r['predictions'][k] for k in EXPERTS]) for r in rows]);return (1-w)*p+w*expert


def score(rows,p):return evaluate([{**r,'predictions':{'p':float(v)}} for r,v in zip(rows,p)],'p')


def execute(rows,env,base,p,paths,rule,delay):
    contracts,events=env;indexed={f"{r['game_id']}:q{r['period']}":(r,float(v)) for r,v in zip(rows,p)}; lookup={(a['game_id'],a['period'],a['side']):a for a in paths};stream=[];gates=Counter()
    for e in events:
        if e['kind']=='checkpoint':
            r,v=indexed[e['id']];side='home' if v>=r['p_market'] else 'away';a=lookup.get((r['game_id'],r['period'],side));d=a['decision'] if a else None
            allowed=rule=='all' or (d is not None and d['spread']<=.03 and (rule=='tight' or (rule=='slow' and abs(d['mid']-a['pre']['mid'])<=.02)))
            if not allowed:gates['filtered']+=1;continue
            e={**e,'entry_p_home':v}
        stream.append(e)
    policy={**base,'execution_delay_seconds':delay};r=candidate(stream,contracts,policy,'all_periods',False);r.pop('checkpoint_decisions');r['screen']=dict(gates);r['risk']=risk(r['journal'],rows);return r


def main(a):
    source=read(a.forecasts);rows=source['predictions'];early=[r for r in rows if r['date']<=CUTOFF];later=[r for r in rows if r['date']>CUTOFF];proto=read(a.protocol);base={**read(Path(proto['intraday_rules'])),'execution_delay_seconds':3,'max_snapshot_depth_fraction':'0.10','entry_market_weight':'0','allow_intraday_sell':False};archive=a.archive;inputs=prepare(archive,archive/'prior.csv.gz',archive/'boundaries.json',archive/'books/hours',archive/'pregame-quotes.json');env=environment(rows,inputs,a,proto,base);paths=reaction(rows,env,inputs,proto)
    days=sorted({r['date'] for r in early})[1:];val=[r for r in early if r['date'] in days];pred={};scores={}
    for name in ('market','fixed25','fixed50','adaptive10','adaptive100'):
        if name.startswith('adaptive'):
            out=[]
            for d in days:out.extend(adaptive([r for r in early if r['date']<d],[r for r in val if r['date']==d],float(name[8:]))[0])
            pred[name]=np.array(out)
        else:pred[name]=fixed(val,0 if name=='market' else float(name[5:])/100)
        scores[name]=score(val,pred[name])
    chosen=min(scores,key=lambda n:scores[n]['log_loss']);dev=environment(val,inputs,a,proto,base);trials=[]
    for name in pred:
        for rule in ('all','tight','slow'):
            normal=execute(val,dev,base,pred[name],paths,rule,3);stress=execute(val,dev,base,pred[name],paths,rule,10);lo=min(normal['risk']['bootstrap_total_profit_95'][0],stress['risk']['bootstrap_total_profit_95'][0]);trials.append(dict(model=name,rule=rule,normal=normal,stress=stress,lower=lo))
    eligible=[t for t in trials if t['lower']>0 and min(t['normal']['fills'],t['stress']['fills'])>=3];selected=max(eligible,key=lambda r:r['lower']) if eligible else None
    lock=dict(scope='Retired development only; no independent scoring',probability_choice=chosen,trade_choice={k:selected[k] for k in ('model','rule')} if selected else None,validation=scores,training_through=CUTOFF,forecasts_sha256=digest(a.forecasts.read_bytes()),orders_submitted=0);record(a.lock,lock)
    late_env=environment(later,inputs,a,proto,base);comparison={};later_predictions={};coefficients={}
    for name in pred:
        if name.startswith('adaptive'):p,coefficients[name]=adaptive(early,later,float(name[8:]))
        else:p=fixed(later,0 if name=='market' else float(name[5:])/100)
        later_predictions[name]=p;comparison[name]=dict(metrics=score(later,p),execution=execute(later,late_env,base,p,paths,'all',3))
    filters={rule:execute(later,late_env,base,later_predictions[chosen],paths,rule,3) for rule in ('tight','slow')};selected_result=execute(later,late_env,base,later_predictions[selected['model']],paths,selected['rule'],3) if selected else dict(net_profit='0',fills=0,reason='no positive bootstrap lower bound on both development scenarios')
    summary={}
    for h in HORIZONS[1:]:
        valid=[(r,r['path'][str(h)]) for r in paths if r['path'][str(h)] is not None];changes=[abs(q['mid']-r['pre']['mid']) for r,q in valid];summary[str(h)]=dict(token_paths=len(valid),games=len({r['game_id'] for r,q in valid}),median_absolute_change=float(np.median(changes)) if changes else None,mean_absolute_change=float(np.mean(changes)) if changes else None,changed_at_least_two_points=sum(x>=.02-1e-12 for x in changes))
    individual=event_reactions(rows,env,inputs,a.archive); event_summary={}
    for kind in ('scoring','substitution','timeout'):
        subset=[r for r in individual if r['kind']==kind];changes=[abs(r['post_5s']['mid']-r['pre']['mid']) for r in subset];event_summary[kind]=dict(token_paths=len(subset),games=len({r['game_id'] for r in subset}),median_absolute_change=float(np.median(changes)) if changes else None,overlapping=sum(r['other_tagged_events_in_5s']>0 for r in subset))
    record(a.out,dict(scope=lock['scope'],individual_event_paths=individual,individual_event_summary=event_summary,paths=paths,reaction_summary=summary,development_trials=trials,comparison=comparison,filters=filters,selected_result=selected_result,adaptive_coefficients=coefficients,lock_sha256=digest(a.lock.read_bytes()),orders_submitted=0));print(summary,'selected',lock['trade_choice'])

if __name__=='__main__':
    p=argparse.ArgumentParser();
    for k in ('archive','forecasts','protocol','lock','out'):p.add_argument(k,type=Path)
    main(p.parse_args())
