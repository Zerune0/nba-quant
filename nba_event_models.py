"""Retrospective event-level win probability with chronological parameter selection."""
import argparse
import csv
import gzip
import json
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from nba_event_replay import FIELDS, ordered, replay
from study_sources import digest, record, save

STATS = ('field_goal_attempts','field_goals_made','offensive_rebounds','defensive_rebounds','steals','turnovers')
GRID = [(0,0.,1.)] + list(product((5,20),(.0,.5,1.),(.1,1.)))


def features(state, prior, window, weight, period_model):
    q,t = state['period'],state['seconds_left']
    seconds = t if period_model else t + max(0,4-q)*720
    scores = state['period_score'] if period_model else state['score']
    margin = scores[0]-scores[1]
    columns = [margin, seconds/720, margin / np.sqrt(1+seconds/60), min(q,5)]
    if window:
        stats = state['period_stats'] if period_model else state['game_stats']
        columns += [stats[0][k]-stats[1][k] for k in STATS]
        recent = state['recent_events'][-window:]
        columns += [sum(e['home'].get(k,0)-e['away'].get(k,0) for e in recent) for k in STATS]
        columns += [prior * np.exp(-weight * (q-1+(720-t)/720))] if weight else [0.]
    return columns


def outcome(scores):
    h,a=scores
    return int(h>a)+int(h>=a)


def collect(path, games, prior, starters=None, ratings=None):
    grouped=defaultdict(list)
    for r in pq.read_table(path,columns=list(FIELDS)).to_pylist():
        gid=str(r['game_id'])
        if gid in games and gid in prior:
            grouped[gid].append(r)
    skipped=Counter()
    valid={}
    for gid in sorted(grouped, key=lambda gid: digest(gid.encode()))[:300]:
        events=grouped[gid]
        try:
            states=list(replay(ordered(events), (starters or {}).get(gid), ratings))
            f=states[-1]
            g=games[gid]
            if f['seconds_left']!=0 or f['period']<4 or f['score']!=(g['home_score'],g['away_score']):
                raise ValueError('Terminal scoreboard mismatch')
        except (ValueError,TypeError,AttributeError) as exc:
            skipped[str(exc)]+=1
            continue
        finals={s['period']:outcome(s['period_score']) for s in states if s['seconds_left']==0}
        valid[gid]=[(s,prior[gid],int(f['score'][0]>f['score'][1]),finals[s['period']])
                    for s in states if s['seconds_left']>0]
    return valid,dict(eligible=len(games),with_events=len(grouped),sampled=min(300,len(grouped)),validated=len(valid),rejected=dict(skipped))


def arrays(games, config, quarter, stride):
    window,weight,_=config
    x,y,ids=[],[],[]
    for gid, states in games.items():
        for state,prior,full,period in states[::stride]:
            x.append(features(state,prior,window,weight,quarter))
            y.append(period if quarter else full)
            ids.append(gid)
    return np.asarray(x),np.asarray(y),np.asarray(ids)


def score(y,p,ids):
    target=np.eye(p.shape[1])[y]
    _,index,counts=np.unique(ids,return_inverse=True,return_counts=True)
    weights=1/counts[index]
    return dict(games=len(counts),events=len(y),
                accuracy=float(np.average(p.argmax(1)==y,weights=weights)),
                log_loss=float(np.average(-np.log(np.maximum(p[np.arange(len(y)),y],1e-15)),weights=weights)),
                brier=float(np.average(np.sum((p-target)**2,axis=1)/(2 if p.shape[1]==2 else 1),weights=weights)))


def fit(data, config, quarter):
    x,y,ids=arrays(data,config,quarter,8)
    _,index,counts=np.unique(ids,return_inverse=True,return_counts=True)
    weights=1/counts[index]
    model=make_pipeline(StandardScaler(),LogisticRegression(C=config[2],max_iter=300))
    return model.fit(x,y,logisticregression__sample_weight=weights)


def assess(model,data,config,quarter,stride):
    x,y,ids=arrays(data,config,quarter,stride)
    return score(y,model.predict_proba(x),ids)


def run(args):
    games=json.loads(args.schedule.read_bytes())['games']
    corpus,coverage,inputs={},{},{}
    for year in (2023,2024,2025,2026):
        path=args.context/f'play_by_play_{year}.parquet'
        prior=args.prior/f'predictions-{year}.csv.gz'
        with gzip.open(prior,'rt') as f:
            probabilities={r['game_id']:float(logit(np.clip(float(r['all_reference']),1e-6,1-1e-6)))
                           for r in csv.DictReader(f)}
        corpus[year],coverage[year]=collect(path,{g['game_id']:g for g in games if g['season']==year and g['status']=='final'},probabilities)
        inputs[year]=dict(pbp=digest(path.read_bytes()),prior=digest(prior.read_bytes()))
    train=corpus[2023]|corpus[2024]
    results={}
    for name,quarter in [('game',False),('quarter',True)]:
        trials=[]
        for config in GRID:
            model=fit(train,config,quarter)
            trials.append(dict(config=config,validation=assess(model,corpus[2025],config,quarter,8)))
        chosen=tuple(min(trials,key=lambda r:r['validation']['log_loss'])['config'])
        record(args.out/f'{name}-selection.json',dict(chosen=chosen,trials=trials))
        trained=train|corpus[2025]
        results[name]={}
        for key,config in [('baseline',GRID[0]),('selected',chosen)]:
            model=fit(trained,config,quarter)
            results[name][key]=assess(model,corpus[2026],config,quarter,1)
            scaler,lr=model.steps[0][1],model.steps[1][1]
            record(args.out/f'{name}-{key}-model.json',dict(config=config,classes=lr.classes_.tolist(),
                   mean=scaler.mean_.tolist(),scale=scaler.scale_.tolist(),
                   coefficients=lr.coef_.tolist(),intercept=lr.intercept_.tolist()))
    record(args.out/'results.json',dict(train=[2023,2024],validation=2025,test=2026,coverage=coverage,
           metrics=results,inputs=inputs,schedule_sha256=digest(args.schedule.read_bytes()),
           code_sha256=digest(Path(__file__).read_bytes()),test_history='Retrospective; previously studied season'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('schedule','context','prior','out'):
        p.add_argument(k,type=Path)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    try:
        with threadpool_limits(limits=1):
            run(args)
    except Exception as exc:
        record(args.out/'failure.json',dict(error=str(exc),type=type(exc).__name__))
        raise
