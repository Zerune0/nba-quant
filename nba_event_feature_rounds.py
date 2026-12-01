"""Chronological, same-event ablations of foul state, phase and verified opening lineups."""
import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from nba_event_comparison import CONFIG, paired_interval
from nba_event_models import collect, features, score
from study_sources import digest, record

# Settled before evaluation: compare additions individually, and a combined candidate.
MODELS = ('baseline','possession','fouls','phase','lineup','combined')


def opening_lineups(path):
    result=defaultdict(lambda: defaultdict(set))
    cols=['game_id','team_id','athlete_id','starter']
    for row in pq.read_table(path,columns=cols).to_pylist():
        if row['starter'] and row['athlete_id'] is not None:
            result[str(row['game_id'])][row['team_id']].add(row['athlete_id'])
    return {gid:teams for gid,teams in result.items() if len(teams)==2
            and all(len(players)==5 for players in teams.values())
            and len(set.union(*teams.values()))==10}


def update_ratings(path, history):
    cols=['athlete_id','minutes','plus_minus']
    for row in pq.read_table(path,columns=cols).to_pylist():
        pid, mins, margin=(row[k] for k in cols)
        if pid is not None and mins is not None and margin is not None and 0<mins<=80:
            try:
                value=float(margin)
            except ValueError:
                if str(margin).strip() not in ('', '--', '-'):
                    raise
                continue
            if np.isfinite(value):
                history[pid][0]+=mins
                history[pid][1]+=value


def design(data, quarter, stride):
    blocks=defaultdict(list)
    labels,ids=[],[]
    for gid,states in data.items():
        for s, prior, full, period in states[::stride]:
            q,t=s['period'],s['seconds_left']
            left=t if quarter else t+max(0,4-q)*720
            a,b=s['period_score'] if quarter else s['score']
            late=left<=120
            side=s['possession']
            stats=s['period_stats']
            blocks['base'].append(features(s,prior,*CONFIG[:2],quarter))
            blocks['possession'].append([side,abs(side),side/np.sqrt(1+left/60)])
            blocks['fouls'].append([z[k] for z in stats for k in ('free_throw_attempts','free_throws_made','fouls')]
                                   +[int('free throw' in s['event_kind'])])
            blocks['phase'].append([late,late*(a-b),late*side,late*prior,max(0,120-left)/120])
            blocks['lineup'].append([s['lineup_known'],s['lineup_margin']])
            blocks['masks'].append([abs(a-b)<=3 and late,s['lineup_known'],q==1])
            labels.append(period if quarter else full)
            ids.append(gid)
    return {k:np.asarray(v) for k,v in blocks.items()},np.asarray(labels),np.asarray(ids)


def columns(blocks, name):
    addition=() if name in ('baseline','possession') else (
        ('fouls','phase','lineup') if name=='combined' else (name,))
    keys=('base',) if name=='baseline' else ('base','possession',*addition)
    return np.column_stack([blocks[k] for k in keys])


def assess(training, test, names):
    train,y,ids=training
    _,idx,count=np.unique(ids,return_inverse=True,return_counts=True)
    block,target,groups=test
    out={}
    for name in names:
        model=make_pipeline(StandardScaler(), LogisticRegression(C=10.,max_iter=500))
        model.fit(columns(train,name),y,logisticregression__sample_weight=1/count[idx])
        out[name]=model.predict_proba(columns(block,name))
    return out


def run(schedule, context, players, pregame, out):
    games=json.loads(schedule.read_bytes())['games']
    history=defaultdict(lambda:[0.,0.])
    initial=players/'player_box_2022.parquet'
    update_ratings(initial,history)
    corpus,coverage,hashes={},{},{2022:dict(players=digest(initial.read_bytes()))}
    for year in (2023,2024,2025,2026):
        pbp=context/f'play_by_play_{year}.parquet'
        roster=context/f'game_rosters_{year}.parquet'
        archive=pregame/f'predictions-{year}.csv.gz'
        with gzip.open(archive,'rt') as f:
            priors={r['game_id']:float(logit(np.clip(float(r['all_reference']),1e-6,1-1e-6)))
                    for r in csv.DictReader(f)}
        ratings={pid:36*margin/(mins+500) for pid,(mins,margin) in history.items()}
        corpus[year],coverage[year]=collect(pbp,{g['game_id']:g for g in games if g['season']==year and g['status']=='final'},
                                            priors,opening_lineups(roster),ratings)
        box=players/f'player_box_{year}.parquet'
        hashes[year]={k:digest(p.read_bytes()) for k,p in dict(pbp=pbp,roster=roster,prior=archive,players=box).items()}
        if year<2026:
            update_ratings(box,history)
    result={}
    for quarter in (False,True):
        name='quarter' if quarter else 'game'
        train=design(corpus[2023]|corpus[2024],quarter,8)
        val=design(corpus[2025],quarter,8)
        metrics={k:score(val[1],p,val[2]) for k,p in assess(train,val,MODELS).items()}
        winner=min(MODELS,key=lambda k:metrics[k]['log_loss'])
        record(out/f'{name}-selection.json',dict(selected=winner,validation=metrics))
        test=design(corpus[2026],quarter,1)
        p=assess(design(corpus[2023]|corpus[2024]|corpus[2025],quarter,8),test,MODELS)
        blocks,y,ids=test
        close_late,known,first=blocks['masks'].T
        result[name]={}
        for group,m in dict(all=np.ones(len(y),dtype=bool),close_late=close_late,lineup_known=known,first_period=first).items():
            result[name][group]={k:dict(**score(y[m],v[m],ids[m]),
                against_possession=paired_interval(y[m],ids[m],v[m],p['possession'][m])) for k,v in p.items()}
        print(name,winner,flush=True)
    record(out/'results.json',dict(results=result,coverage=coverage,inputs=hashes,model_c=10.,
        training=[2023,2024],selection=2025,evaluation=2026,retrospective=True,
        schedule_sha256=digest(schedule.read_bytes()),code_sha256=digest(Path(__file__).read_bytes()),
        replay_sha256=digest(Path('nba_event_replay.py').read_bytes())))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('schedule','context','players','pregame','out'):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    try:
        with threadpool_limits(limits=2):
            run(a.schedule,a.context,a.players,a.pregame,a.out)
    except Exception as exc:
        record(a.out/'failure.json',dict(error=str(exc),kind=type(exc).__name__))
        raise
