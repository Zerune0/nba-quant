"""Forecast next-quarter opening exposure and audit full-game probabilities by score state."""
import argparse
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from nba_event_comparison import paired_interval
from nba_event_models import score
from nba_three_layer import rating
from nba_three_layer_depth import VARIANTS, build
from study_sources import digest, record

WINDOW=180
CLOSE=5
METHODS=('baseline','rotation_recent','current_lineup')
ROTATION_EVAL=(2025,2026)


def minutes_label(period, plays, states):
    indexed=[(p,s) for p,s in zip(plays,states,strict=True) if s['period']==period]
    anchor=next((i for i,(_,s) in enumerate(indexed) if s['on_court']
                 and 540<s['seconds_left']<=720),None)
    if anchor is None:
        return None
    teams=[str(indexed[0][0][f'{side}_team_id']) for side in ('home','away')]
    active=[set(map(str,side)) for side in indexed[anchor][1]['on_court']]

    def swap(play, reverse=False):
        if play['type_text'].casefold()!='substitution':
            return
        team=str(play['team_id'])
        enter,leave=(str(play['athlete_id_1']),str(play['athlete_id_2']))
        if reverse:
            enter,leave=leave,enter
        lineup=active[teams.index(team)]
        if 'None' in (enter,leave) or leave not in lineup or any(enter in x for x in active):
            raise ValueError('Conflicting substitution')
        lineup.remove(leave)
        lineup.add(enter)

    try:
        for play,_ in reversed(indexed[:anchor+1]):
            swap(play,reverse=True)
        minutes=[Counter(),Counter()]
        previous=720.
        for play,state in indexed:
            end=max(720-WINDOW,state['seconds_left'])
            for lineup,ledger in zip(active,minutes,strict=True):
                for player in lineup:
                    ledger[player]+=(previous-end)/60
            if end==720-WINDOW:
                return minutes
            swap(play)
            if state['on_court'] and [set(map(str,x)) for x in state['on_court']]!=active:
                return None
            team,actor=str(play['team_id']),str(play['athlete_id_1'])
            if (team in teams and actor!='None' and (play['shooting_play'] or play['type_text'].casefold() in
                    ('defensive rebound','offensive rebound')) and actor not in active[teams.index(team)]):
                return None
            previous=end
    except (KeyError,ValueError,TypeError,AttributeError):
        return None
    return None


def projected_minutes(raw):
    # Project onto five players times three minutes, with at most three per player.
    raw=np.asarray(raw)
    if len(raw)<5:
        return np.clip(raw,0,3)
    lower,upper=min(raw)-3,max(raw)
    for _ in range(30):
        midpoint=(lower+upper)/2
        if np.clip(raw-midpoint,0,3).sum()>15:
            lower=midpoint
        else:
            upper=midpoint
    return np.clip(raw-(lower+upper)/2,0,3)


def candidates(team, i, q, rotations, elapsed, lineup):
    previous=[{str(p):m for p,m in past.items()} for past in rotations[team]]
    active=set(map(str,lineup[i])) if lineup else set()
    pools=set(active)|set().union(*previous)
    # Players seen in the game for the other team are excluded via the team candidate pool.
    def values(player):
        times=[past.get(player,0.) for past in previous]
        return [float(np.mean(times)) if times else 0.,times[-1] if times else 0.,
                float(player in active),elapsed.get(player,0.),float(bool(lineup)),q,
                sum(t>0 for t in times)]
    return sorted(pools),[values(p) for p in sorted(pools)]


def collect_observer():
    outcomes=defaultdict(list)
    close=defaultdict(list)
    def observe(year,target,checkpoint,gid,state,label,data,sides,rotations,elapsed,ratings,plays,states):
        q=state['period']
        margin=state['score'][0]-state['score'][1]
        if target=='game':
            close[year,checkpoint].append((gid,q,margin,label,bool(state['on_court'])))
            return
        truth=minutes_label(q+1,plays,states) if q<=3 else None
        elapsed={str(p):m for p,m in elapsed.items()}
        sides_data=[]
        for i,team in enumerate(sides):
            players,x=candidates(team,i,q,rotations,elapsed,state['on_court'])
            values={str(p):rating(p,ratings) for p in ratings if str(p) in set(players)}
            abilities=np.asarray([values.get(p,np.zeros(2)) for p in players]).reshape(-1,2)
            sides_data.append((players,x,abilities,truth[i] if truth else None))
        outcomes[year].append((gid,q,label,data,sides_data))
    return observe,outcomes,close


def exposure_features(rows, model):
    result=[]
    for gid,q,label,blocks,sides in rows:
        summaries=[]
        for players,x,abilities,_ in sides:
            raw=model.predict(x) if x else []
            minutes=projected_minutes(raw) if len(raw) else np.asarray([])
            summaries.append(minutes@abilities/max(1.,minutes.sum()))
        result.append((summaries[0]-summaries[1]).tolist())
    return result


def exposure_accuracy(rows, model):
    errors=defaultdict(list)
    uncovered=0
    for _,q,_,_,sides in rows:
        if q>3 or sides[0][3] is None:
            continue
        for players,x,_,truth in sides:
            actual={p for p,m in truth.items() if m>1e-9}
            uncovered+=len(actual-set(players))
            x=np.asarray(x).reshape(-1,7)
            estimates={'rotation':projected_minutes(x[:,0]*3/48) if len(x) else [],
                       'current_lineup':projected_minutes(x[:,2]*3) if len(x) else [],
                       'model':projected_minutes(model.predict(x)) if len(x) else []}
            for key,minutes in estimates.items():
                forecast=dict(zip(players,minutes,strict=True))
                picked={p for p,_ in sorted(forecast.items(),key=lambda item:(-item[1],item[0]))[:5]}
                mae=sum(abs(forecast.get(p,0)-truth.get(p,0)) for p in actual|set(players))
                errors[key].append((mae/len(actual|set(players)),len(picked&actual)/max(1,len(actual))))
    return dict(team_windows=len(errors['model']),unlisted_actual_appearances=uncovered,
                metrics={key:dict(player_minute_mae=np.mean(x,axis=0)[0],top5_recall=np.mean(x,axis=0)[1])
                         for key,x in errors.items()})


def next_period(rows):
    fit=[]
    targets=[]
    for year in (2023,2024):
        for _,q,_,_,sides in rows[year]:
            for players,x,_,truth in sides:
                if q<=3 and truth is not None:
                    fit.extend(x)
                    targets.extend(truth.get(p,0.) for p in players)
    model=make_pipeline(StandardScaler(),Ridge(alpha=100.)).fit(fit,targets)
    train=[row for year in (2023,2024) for row in rows[year] if row[1]<=3]
    result={}
    for year in ROTATION_EVAL:
        test=[row for row in rows[year] if row[1]<=3]
        feature=lambda rr,cols: [sum((row[3][c] for c in cols),[]) for row in rr]
        ids,y=np.array([r[0] for r in test]),np.array([r[2] for r in test])
        weights=Counter(r[0] for r in train)
        probabilities={}
        for name in (*METHODS,'predicted_exposure'):
            method='rotation_recent' if name=='predicted_exposure' else name
            x,tx=(feature(rr,VARIANTS[method]) for rr in (train,test))
            if name=='predicted_exposure':
                x=[a+b for a,b in zip(x,exposure_features(train,model),strict=True)]
                tx=[a+b for a,b in zip(tx,exposure_features(test,model),strict=True)]
            clf=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=500))
            clf.fit(x,[row[2] for row in train],logisticregression__sample_weight=[1/weights[r[0]] for r in train])
            probabilities[name]=clf.predict_proba(tx)
        result[year]=dict(minutes=exposure_accuracy(test,model),scores={key:score(y,p,ids) for key,p in probabilities.items()},
            paired=paired_interval(y,ids,probabilities['predicted_exposure'],probabilities['rotation_recent']))
    return result


def stratify(folder, observed):
    contract=json.loads((folder/'results.json').read_bytes())
    saved=json.loads(gzip.decompress((folder/'predictions.json.gz').read_bytes()))['2026']
    names=list(contract['model_columns'])
    report={}
    for stage in ('boundary','midperiod'):
        key='game:'+stage
        evidence=saved[key]
        checkpoints=observed[2026,stage]
        groups=defaultdict(list)
        for (gid,q,margin,y,known),row in zip(checkpoints,evidence,strict=True):
            if [gid,q,known,y]!=row[:4]:
                raise ValueError('Original probability rows do not match replay')
            stratum='close_0_5' if abs(margin)<=CLOSE else 'margin_6_10' if abs(margin)<=10 else 'margin_11_plus'
            groups[min(q,4),stratum].append(row)
        report[stage]={}
        for (q,bucket),rows in sorted(groups.items()):
            y,ids=np.asarray([r[3] for r in rows]),np.asarray([r[0] for r in rows])
            probs={m:np.asarray([r[4+names.index(m)] for r in rows]) for m in METHODS}
            report[stage][f'{q}:{bucket}']=dict(scores={m:score(y,p,ids) for m,p in probs.items()},
                paired={m:paired_interval(y,ids,probs[m],probs['baseline']) for m in METHODS[1:]})
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ('schedule','context','players','pregame','historical','out'):
        parser.add_argument(k,type=Path)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    observer,rows,checkpoints=collect_observer()
    with threadpool_limits(limits=2):
        _,_,sources=build(args.schedule,args.context,args.players,args.pregame,observer=observer)
        record(args.out/'results.json',dict(next_period=next_period(rows),full_game=stratify(args.historical,checkpoints),
            historical_inputs=sources,schedule_sha256=digest(args.schedule.read_bytes()),
            source_predictions_sha256=digest((args.historical/'predictions.json.gz').read_bytes())))
