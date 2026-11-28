"""Exploratory prior-day injury/depth-chart ablation restricted to development dates."""
import argparse
import json
from collections import defaultdict
from datetime import date,timedelta
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from sklearn.linear_model import LogisticRegression

from nba_feature_study import feature_stream
from nba_games import ET,parse_time
from nba_identity import team_code
from study_features import verified_bytes
from study_models import metrics
from study_sources import digest,record

FOLDS=[('2026-11-01','2026-11-06'),('2026-11-07','2026-11-12')]


def run(root,out):
    context=root/'context'
    metadata=json.loads((context/'manifest.json').read_bytes())
    def get(kind,columns):
        f=next(f for f in metadata['files'] if f['table']==kind and f['season']==2027)
        p=context/f['file']
        verified_bytes(p,f['sha256'])
        return pq.read_table(p,columns=columns).to_pylist()
    charts=defaultdict(dict)
    team_ids={}
    for r in get('depthcharts',['as_of_date','team_id','team_abbreviation','athlete_id','depth_rank','position_slot','espn_timestamp']):
        day=r['as_of_date']
        team=team_code(r['team_abbreviation'])
        if not team or r['depth_rank']!=1 or str(day)>'2026-11-12':
            continue
        if r['espn_timestamp'] and parse_time(r['espn_timestamp']).astimezone(ET).date()>day+timedelta(days=1):
            continue
        charts[(day,team)][r['position_slot']]=r['athlete_id']
        team_ids[r['team_id']]=team
    latest={}
    observed=set()
    for r in get('injuries',['as_of_date','team_id','athlete_id','status','injury_date']):
        day=r['as_of_date']
        if not r['injury_date'] or str(day)>'2026-11-12':
            continue
        stamp=parse_time(r['injury_date'])
        if stamp.astimezone(ET).date()>day:
            continue
        observed.add(day)
        key=(day,team_ids.get(r['team_id']),r['athlete_id'])
        if key not in latest or latest[key][0]<stamp:
            latest[key]=(stamp,r['status'])
    games=[g for g in json.loads((root/'schedule/games.json').read_bytes())['games'] if g['status']=='final' and g['date']<='2026-11-12']
    by_id={g['game_id']:g for g in games}
    rows=[]
    excluded=0
    for r in feature_stream(games):
        if r['season']!=2027:
            continue
        g=by_id[r['game_id']]
        cutoff=date.fromisoformat(g['date'])-timedelta(days=2)
        teams=(g['home'],g['away'])
        slots=[charts.get((cutoff,t),{}) for t in teams]
        if cutoff not in observed or any(len(s)!=5 for s in slots):
            excluded+=1
            continue
        impacts=[]
        for team,chart in zip(teams,slots):
            statuses=[latest.get((cutoff,team,player),(None,None))[1] for player in set(chart.values())]
            impacts.append((statuses.count('Out'),statuses.count('Day-To-Day')))
        rows.append(dict(game_id=r['game_id'],date=g['date'],snapshot=cutoff.isoformat(),y=r['result'],
                         x=[r['features'][1],impacts[0][0]-impacts[1][0],impacts[0][1]-impacts[1][1]]))
    fits=[]
    for first,last in FOLDS:
        tr=[r for r in rows if r['date']<first]
        va=[r for r in rows if first<=r['date']<=last]
        for n,name in [(1,'elo_logit'),(3,'elo_plus_reported_depth_leader_status')]:
            model=LogisticRegression(C=1.,max_iter=500).fit([r['x'][:n] for r in tr],[r['y'] for r in tr])
            p=model.predict_proba([r['x'][:n] for r in va])[:,1]
            fits.append(dict(model=name,train_from=tr[0]['date'],train_to=tr[-1]['date'],n_train=len(tr),
                             test_from=first,test_to=last,parameters=model.coef_.tolist(),intercept=model.intercept_.tolist(),
                             metrics=metrics([r['y'] for r in va],p)))
    record(out/'ablation.json',dict(archive_sha256=digest((context/'manifest.json').read_bytes()),
           schedule_sha256=digest((root/'schedule/games.json').read_bytes()),code_sha256=digest(Path(__file__).read_bytes()),
           end='2026-11-12',depth_chart_lag_days=2,missing_snapshot_exclusions=excluded,eligible=len(rows),
           parameters=dict(C=1.,max_iter=500),folds=fits,rows=rows,
           note='研究变量为两日前榜首球员获报 Out/Day-To-Day 的人数差。未列入报告仅表示未观测到该状态。'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    try:
        run(a.data,a.out)
    except Exception as exc:
        record(a.out/'failure.json',dict(error=str(exc)))
        raise
