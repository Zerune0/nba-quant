"""Compare team, period and player forecasts on identical historical game states."""
import argparse
import csv
import gzip
import json
from collections import Counter, defaultdict, deque
from itertools import groupby
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from nba_event_comparison import paired_interval
from nba_event_feature_rounds import opening_lineups
from nba_event_models import FIELDS, features, outcome, score
from nba_event_replay import ordered, replay
from nba_identity import team_code
from study_sources import digest, record

SPEC=Path(__file__).resolve().parent/'experiments/three-layer/protocol.json'
LAYERS=('team','period','player')
DECAYS=(.25,.5,.75,1.)
EXPANDED_SPEC=SPEC.parent.parent/'expanded-player-history/protocol.json'
BOX_COLUMNS=['game_id','athlete_id','team_abbreviation','minutes','plus_minus','points']


def box_rows(path):
    by_game=defaultdict(list)
    for r in pq.read_table(path,columns=BOX_COLUMNS).to_pylist():
        minutes=r['minutes']
        if r['athlete_id'] is None or minutes is None or not 0<minutes<=80:
            continue
        try:
            pm=float(r['plus_minus'])
            points=float(r['points'])
        except (ValueError,TypeError):
            continue
        if np.isfinite([pm,points]).all():
            by_game[str(r['game_id'])].append((r['athlete_id'],team_code(r['team_abbreviation']),minutes,pm,points))
    return by_game


def accumulate(totals, line):
    pid,_,mins,margin,points=line
    totals[pid]+=np.array([mins,margin,points])


def rating(pid, totals):
    minutes,margin,points=totals.get(pid,(0.,0.,0.))
    return np.array([36*margin,36*points])/(minutes+500.)


def player_features(teams, totals, season, rotations, lineup=None):
    sides=[]
    for i,team in enumerate(teams):
        weights=Counter()
        if lineup:
            weights.update(lineup[i])
        else:
            for past in rotations[team]:
                weights.update(past)
        count=sum(weights.values())
        sides.append(sum((w*np.r_[rating(pid,totals),rating(pid,season)] for pid,w in weights.items()),
                         start=np.zeros(4))/max(1,count))
    return sides[0]-sides[1]


def game_rows(path, eligible):
    result=defaultdict(list)
    for row in pq.read_table(path,columns=list(FIELDS)).to_pylist():
        gid=str(row['game_id'])
        if gid in eligible:
            result[gid].append(row)
    return result


def build(schedule,context,players,pregame,*, live_state=None, expanded=False, comparison=False, years=(2023,2024,2025,2026), prior_override=None, rotation_observer=None, through=None):
    schedule_games=json.loads(schedule.read_bytes())['games']
    if through is not None:
        schedule_games=[g for g in schedule_games if g['date']<=through]
    totals=defaultdict(lambda:np.zeros(3))
    year_totals={2022:defaultdict(lambda:np.zeros(3))}
    past_games={g['game_id'] for g in schedule_games if g['season']==2022 and g['status']=='final'}
    opening_box=players/'player_box_2022.parquet'
    for gid,lines in box_rows(opening_box).items():
        if gid in past_games:
            for line in lines:
                accumulate(totals,line)
                accumulate(year_totals[2022],line)
    period_history=defaultdict(lambda:np.zeros(2))
    corpus,audit={},{}
    hashes={'initial_player_box':digest(opening_box.read_bytes())}
    for year in years:
        current=defaultdict(lambda:np.zeros(3))
        rotations=defaultdict(lambda:deque(maxlen=5))
        games=[g for g in schedule_games if g['status']=='final' and g['season']==year]
        games.sort(key=lambda g:(g['date'],g['game_id']))
        pbp=context/f'play_by_play_{year}.parquet'
        roster=context/f'game_rosters_{year}.parquet'
        box=players/f'player_box_{year}.parquet'
        pre=pregame/f'predictions-{year}.csv.gz'
        if prior_override is None:
            with gzip.open(pre,'rt') as f:
                priors={r['game_id']:float(r['all_reference']) for r in csv.DictReader(f)}
        else:
            priors={g['game_id']:prior_override[g['game_id']] for g in games if g['game_id'] in prior_override}
        events=game_rows(pbp,{g['game_id'] for g in games if g['game_id'] in priors})
        chosen=set(events) if expanded else set(sorted(events,key=lambda k:digest(k.encode()))[:300])
        boxes=box_rows(box)
        starters=opening_lineups(roster)
        boundaries,dynamic=[],[]
        n=Counter()
        for _, batch in groupby(games,key=lambda g:g['date']):
            day=list(batch)
            period_updates=[]
            weighted={}
            if expanded:
                for decay in DECAYS[:-1]:
                    bank=defaultdict(lambda:np.zeros(3))
                    for past_year, figures in year_totals.items():
                        for pid, stats in figures.items():
                            bank[pid]+=stats*decay**(year-past_year)
                    for pid,stats in current.items():
                        bank[pid]+=stats
                    weighted[decay]=bank
                weighted[1.]=totals
            for g in day:
                gid=g['game_id']
                if gid not in chosen:
                    continue
                sides=(g['home'],g['away'])
                try:
                    states=list(replay(ordered(events[gid]),starters.get(gid)))
                    last=states[-1]
                    if last['seconds_left'] or last['period']<4 or last['score']!=(g['home_score'],g['away_score']):
                        raise ValueError('Final score mismatch')
                except (ValueError,TypeError,IndexError):
                    n['rejected']+=1
                    continue
                ends={}
                for s in states:
                    if s['seconds_left']==0 and s['event_kind'] in ('end period','end game'):
                        ends.setdefault(s['period'],s)
                actual={s['period']:outcome(s['period_score']) for s in states if not s['seconds_left']}
                margins={s['period']:s['period_score'][0]-s['period_score'][1]
                         for s in states if not s['seconds_left']}
                if not all(q in ends for q in range(1,last['period'])):
                    n['missing_boundary']+=1
                    continue
                n['verified']+=1
                final=int(g['home_score']>g['away_score'])
                prior=logit(np.clip(priors[gid],1e-6,1-1e-6))
                def player_vector(lineup=None):
                    if not expanded:
                        return player_features(sides,totals,current,rotations,lineup).tolist()
                    return {str(d):player_features(sides,bank,current,rotations,lineup).tolist()
                            for d,bank in weighted.items()}
                projected=player_vector()
                if rotation_observer is not None:
                    rotation_observer(g, rotations)
                lineup_features={}
                for q,s in ends.items():
                    if q>=4 and s['score'][0]!=s['score'][1]:
                        continue
                    if q+1 not in actual:
                        continue
                    hist=[period_history[team,q+1] for team in sides]
                    historical=hist[0][0]/(10+hist[0][1])-hist[1][0]/(10+hist[1][1])
                    prior_quarters=[ends[i]['period_score'][0]-ends[i]['period_score'][1] for i in range(1,q+1)]
                    team=[prior,q,max(0,4-q)]
                    period=features(s,prior,5,.5,False)+[historical,*((prior_quarters+[0]*4)[:4])]
                    row=(gid,team,period,projected,final,actual[q+1])
                    if comparison:
                        lead=s['score'][0]-s['score'][1]
                        terminal=g['home_score']-g['away_score']
                        row+=(lead,terminal-lead,margins[q+1],s['recent_events'])
                    boundaries.append(row)
                for s in states:
                    if comparison or not s['seconds_left'] or not s['on_court']:
                        continue
                    lineup=s['on_court']
                    if lineup not in lineup_features:
                        lineup_features[lineup]=player_vector(lineup)
                    player=lineup_features[lineup]
                    dynamic.append((gid,[prior,s['period'],s['seconds_left']/720],
                        features(s,prior,5,.5,True)+[s['score'][0]-s['score'][1]],
                        player,final,actual[s['period']]))
                for q,s in ends.items():
                    delta=s['period_score'][0]-s['period_score'][1]
                    period_updates.extend([(sides[0],q,delta),(sides[1],q,-delta)])
            for team,q,delta in period_updates:
                period_history[team,q]+=np.array([delta,1])
            # Only after every prediction on this date may any box score update the state.
            for g in day:
                by_team=defaultdict(dict)
                for line in boxes.get(g['game_id'],[]):
                    accumulate(totals,line)
                    accumulate(current,line)
                    pid,team,minutes,*_=line
                    by_team[team][pid]=minutes
                for team in (g['home'],g['away']):
                    rotations[team].append(by_team[team])
        year_totals[year]=current
        corpus[year]=dict(boundary=boundaries,dynamic=dynamic)
        audit[year]=dict(counts=n,boundary=len(boundaries),dynamic=len(dynamic),
                         dynamic_games=len({r[0] for r in dynamic}))
        hashes[year]={k:digest(v.read_bytes()) for k,v in dict(pbp=pbp,roster=roster,box=box,**({'pregame':pre} if prior_override is None else {})).items()}
    if live_state is not None:
        live_state.update(totals=totals,period_history=period_history,year_totals=year_totals)
    return corpus,audit,hashes


def vectors(rows, layer, target, stride, decay=1.):
    # Sampling starts once per game, keeping competition between changes on an identical set of events.
    subset=[row for _,group in groupby(rows,key=lambda r:r[0]) for row in list(group)[::stride]]
    width=LAYERS.index(layer)+2
    return (np.array([sum((r[i][str(decay)] if isinstance(r[i],dict) else r[i] for i in range(1,width)),[]) for r in subset]),
            np.array([r[target] for r in subset]),np.array([r[0] for r in subset]))


def fit(x,y,ids,c):
    _,ix,counts=np.unique(ids,return_inverse=True,return_counts=True)
    m=make_pipeline(StandardScaler(),LogisticRegression(max_iter=500,C=c))
    return m.fit(x,y,logisticregression__sample_weight=1/counts[ix])


def evaluate(corpus,out,expanded=False):
    result={}
    for stage,second in [('boundary','next_period'),('dynamic','current_period')]:
        train=corpus[2023][stage]+corpus[2024][stage]
        val=corpus[2025][stage]
        stride=8 if stage=='dynamic' else 1
        for target,index in [('game',4),(second,5)]:
            key=f'{stage}-{target}'
            selection={}
            for layer in LAYERS:
                trials=[]
                for decay in (DECAYS if expanded and layer=='player' else (1.,)):
                    x,y,ids=vectors(val,layer,index,stride,decay)
                    data=vectors(train,layer,index,stride,decay)
                    for c in (.1,1.,10.):
                        trials.append(dict(c=c,decay=decay,**score(y,fit(*data,c).predict_proba(x),ids)))
                best=min(trials,key=lambda r:r['log_loss'])
                selection[layer]=dict(c=best['c'],decay=best['decay'],validation=trials)
            if expanded:
                trials=[r for r in selection['player']['validation'] if r['decay']==1.]
                selection['player_equal']=min(trials,key=lambda r:r['log_loss'])
            record(out/f'{key}-selection.json',selection)
            pred={}
            for layer in selection:
                base='player' if layer=='player_equal' else layer
                decay=selection[layer]['decay']
                model=fit(*vectors(train+val,base,index,stride,decay),selection[layer]['c'])
                x,y,ids=vectors(corpus[2026][stage],base,index,1,decay)
                pred[layer]=model.predict_proba(x)
                scaler,lr=(step[1] for step in model.steps)
                record(out/f'{key}-{layer}-model.json',dict(classes=lr.classes_.tolist(),mean=scaler.mean_.tolist(),
                    scale=scaler.scale_.tolist(),coef=lr.coef_.tolist(),intercept=lr.intercept_.tolist()))
            result[key]=dict(metrics={k:score(y,p,ids) for k,p in pred.items()},
                             paired={f'{a}_vs_{b}':paired_interval(y,ids,pred[a],pred[b])
                                     for a,b in [('period','team'),('player','period')]+([('player','player_equal')] if expanded else [])})
            print(key,flush=True)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('schedule','context','players','pregame','out'):
        p.add_argument(k,type=Path)
    p.add_argument('--expanded',action='store_true')
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    try:
        with threadpool_limits(limits=2):
            corpus,coverage,hashes=build(a.schedule,a.context,a.players,a.pregame,expanded=a.expanded)
            result=evaluate(corpus,a.out,a.expanded)
        record(a.out/'results.json',dict(protocol_sha256=digest((EXPANDED_SPEC if a.expanded else SPEC).read_bytes()),coverage=coverage,inputs=hashes,
            schedule_sha256=digest(a.schedule.read_bytes()),code_sha256=digest(Path(__file__).read_bytes()),
            replay_sha256=digest(Path('nba_event_replay.py').read_bytes()),metrics=result))
    except Exception as exc:
        record(a.out/'failure.json',dict(error=str(exc),kind=type(exc).__name__))
        raise
