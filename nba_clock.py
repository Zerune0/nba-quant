"""Clock-aware regulation win probabilities from public play-by-play and timestamped scoreboards."""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression

from nba_feature_study import feature_stream
from nba_games import ET, parse_time
from nba_identity import team_code
from sdv_data import read_public
from study_features import verified_bytes
from study_models import metrics
from study_sources import digest, record, save

SPEC=Path(__file__).resolve().parent/'experiments/2026-11-27/clock_protocol.json'


def design(elo_logit,margin,remaining):
    frac=np.asarray(remaining)/2880
    return np.column_stack((np.asarray(elo_logit)*np.sqrt(frac),
                            np.asarray(margin)/np.sqrt(1+np.asarray(remaining)/60),frac))


def states(root):
    manifest=json.loads((root/'context/manifest.json').read_bytes())
    spec=json.loads(SPEC.read_bytes())
    dataset=json.loads((root/'schedule/games.json').read_bytes())
    games=[g for g in dataset['games'] if g['status']=='final' and g['date']<spec['calibration_end_exclusive']]
    index=pd.DataFrame([dict(gid=r['game_id'],elo=r['raw_probability'],y=r['result'],day=r['date'],season=r['season'])
                        for r in feature_stream(games)])
    sides={g['game_id']:(g['home'],g['away']) for g in games}
    columns=['game_id','game_play_number','period_number','clock_minutes','clock_seconds','home_score','away_score',
             'home_team_abbrev','away_team_abbrev']
    groups=[]
    for entry in manifest['files']:
        if entry['table']!='pbp' or entry['state']!='verified':
            continue
        path=root/'context'/entry['file']
        verified_bytes(path,entry['sha256'])
        df=pq.read_table(path,columns=columns).to_pandas()
        df['gid']=df.game_id.astype(str)
        df=df[df.gid.isin(sides)].copy()
        if df.empty:
            continue
        for gid,h,a in df[['gid','home_team_abbrev','away_team_abbrev']].drop_duplicates().itertuples(index=False,name=None):
            if (team_code(h),team_code(a))!=sides[gid]:
                raise ValueError('Play-by-play team orientation differs: '+gid)
        clock=60*df.clock_minutes+df.clock_seconds
        valid=(df.period_number.between(1,4)&clock.between(0,720)&df.home_score.between(0,250)&
               df.away_score.between(0,250)&df.game_play_number.notna())
        df=df.loc[valid].copy()
        df['remaining']=(4-df.period_number)*720+clock.loc[df.index]
        df=df[df.remaining.between(.001,2879.999)].copy()
        df['bin']=((2880-df.remaining)//180).astype(int)
        df['margin']=df.home_score-df.away_score
        df=df.sort_values(['gid','game_play_number']).drop_duplicates(['gid','bin'],keep='first')
        groups.append(df[['gid','remaining','margin','bin']])
    sample=pd.concat(groups).merge(index,on='gid',validate='many_to_one')
    return sample.sort_values(['day','gid','bin'])


def fit(rows):
    x=design(logit(rows.elo),rows.margin,rows.remaining)
    weights=1/rows.groupby('gid').gid.transform('size').to_numpy()
    return LogisticRegression(C=10.,max_iter=500).fit(x,rows.y,sample_weight=weights)


def probability(rows,model):
    return model.predict_proba(design(logit(rows.elo),rows.margin,rows.remaining))[:,1]


def train_clock(root,out):
    spec=json.loads(SPEC.read_bytes())
    rows=states(root)
    folds=[]
    for season in spec['rolling']:
        tr,va=rows[rows.season<season],rows[rows.season==season]
        p=probability(va,fit(tr))
        folds.append(dict(season=season,fit_from=tr.day.min(),fit_through=tr.day.max(),test_from=va.day.min(),
                          test_through=va.day.max(),games=va.gid.nunique(),states=len(va),clock=metrics(va.y,p),
                          pregame_elo=metrics(va.y,va.elo)))
    tr=rows[rows.day<spec['fit_end_exclusive']]
    ca=rows[rows.day>=spec['fit_end_exclusive']]
    model=fit(tr)
    p=probability(ca,model)
    w=1/ca.groupby('gid').gid.transform('size').to_numpy()
    scale=LogisticRegression(C=10.,max_iter=500).fit(logit(np.clip(p,1e-12,1-1e-12)).reshape(-1,1),ca.y,sample_weight=w)
    source_files=['nba_clock.py','nba_feature_study.py','nba_forecast.py','study_models.py']
    record(out/'clock.json',dict(spec_sha256=digest(SPEC.read_bytes()),coefs=model.coef_[0].tolist(),
           intercept=float(model.intercept_[0]),cal_slope=scale.coef_[0,0],cal_intercept=scale.intercept_[0],
           raw_manifest_sha256=digest((root/'context/manifest.json').read_bytes()),schedule_sha256=digest((root/'schedule/games.json').read_bytes()),
           code_sha256={f:digest((SPEC.parents[2]/f).read_bytes()) for f in source_files},rolling=folds,
           training=dict(games=tr.gid.nunique(),states=len(tr),first=tr.day.min(),last=tr.day.max()),
           calibration=dict(games=ca.gid.nunique(),states=len(ca),first=ca.day.min(),last=ca.day.max())))


def current(root,out,clock_path,frozen):
    from nba_study import score_snapshot
    from nba_forecast import EloState
    # Archive response BEFORE inference. The capture time is the upper bound of information used.
    url='https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard'
    raw=read_public(url)
    received=datetime.now(timezone.utc)
    save(out/'scoreboard.json',raw)
    record(out/'receipt.json',{'scoreboard':dict(url=url,sha256=digest(raw),received_at=received.isoformat())})
    score_snapshot(root,out,frozen,out)
    model=json.loads(clock_path.read_bytes())
    schedule=(root/'schedule/games.json').read_bytes()
    data=json.loads(schedule)
    if data.get('source')!='sportsdataverse_espn' or not data.get('pagination_complete') or parse_time(data['completed_at_utc'])>received:
        raise ValueError('Complete independent history available at observation time required')
    day=received.astimezone(ET).date().isoformat()
    history=[g for g in data['games'] if g['status']=='final' and g['date']<day]
    if (received.astimezone(ET).date()-datetime.fromisoformat(max(g['date'] for g in history)).date()).days>7:
        raise ValueError('Stale team history')
    state=EloState().fit(history)
    games={g['game_id']:g for g in data['games']}
    rows=[]
    for e in json.loads(raw)['events']:
        status=e['status']
        q=status['period']
        if status['type']['state']!='in' or not 1<=q<=4 or not 0<=status['clock']<=720:
            continue
        t={r['homeAway']:r for r in e['competitions'][0]['competitors']}
        g=games.get(e['id'])
        if not g or any(team_code(t[s]['team']['abbreviation'])!=g[s] for s in ('home','away')) or g['date']!=day or parse_time(g['start_utc'])!=parse_time(e['date']) or parse_time(e['date'])>received:
            continue
        remaining=(4-q)*720+status['clock']
        if remaining<=0:
            continue
        margin=int(t['home']['score'])-int(t['away']['score'])
        x=design([logit(state.predict_home(g))],[margin],[remaining])[0]
        z=np.dot(x,model['coefs'])+model['intercept']
        rows.append(dict(game_id=e['id'],home=g['home'],away=g['away'],period=q,clock=status['displayClock'],
                         margin=margin,home_probability=float(expit(model['cal_intercept']+model['cal_slope']*z))))
    computed=datetime.now(timezone.utc)
    checkpoint=json.loads((out/'snapshot_predictions.json').read_bytes())
    pre=[r for r in checkpoint['forecasts'] if r['quarter_completed']==0 and parse_time(r['start_utc'])>computed]
    record(out/'issued.json',dict(received_at=received.isoformat(),issued_at=computed.isoformat(),source_sha256=digest(raw),
           historical_schedule_sha256=digest(schedule),clock_sha256=digest(clock_path.read_bytes()),model_lock_sha256=digest((frozen/'lock.json').read_bytes()),
           pregame=pre,live=rows,orders_submitted=0))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['train','now'])
    for k in ('data','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--clock',type=Path)
    p.add_argument('--frozen',type=Path)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    try:
        if a.mode=='train':
            train_clock(a.data,a.out)
        else:
            current(a.data,a.out,a.clock,a.frozen)
    except Exception as exc:
        record(a.out/'failure.json',dict(kind=type(exc).__name__,error=str(exc)))
        raise
