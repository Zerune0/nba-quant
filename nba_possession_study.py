"""Test a conservative event-derived possession feature against the fitted live baseline."""
import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from nba_event_comparison import CONFIG, paired_interval
from nba_event_models import collect, features, score
from study_sources import digest, record

CANDIDATES=((False,1.),(True,.1),(True,1.),(True,10.))


def design(corpus, quarter, stride):
    x,y,ids,close,late=[],[],[],[],[]
    for gid, snapshots in corpus.items():
        for s, prior, game_result, period_result in snapshots[::stride]:
            t=s['seconds_left']
            left=t if quarter else t+max(0,4-s['period'])*720
            a,b=s['period_score'] if quarter else s['score']
            side=s['possession']
            x.append(features(s,prior,*CONFIG[:2],quarter)+[side,abs(side),side/np.sqrt(1+left/60)])
            y.append(period_result if quarter else game_result)
            ids.append(gid)
            close.append(abs(a-b)<=3)
            late.append(left<=120)
    return tuple(map(np.asarray,(x,y,ids,close,late)))


def subset(x, use):
    return x if use else x[:,:-3]


def fit(data, use, c):
    x,y,ids,*_=data
    _,index,counts=np.unique(ids,return_inverse=True,return_counts=True)
    model=make_pipeline(StandardScaler(),LogisticRegression(C=c,max_iter=300))
    return model.fit(subset(x,use),y,logisticregression__sample_weight=1/counts[index])


def study(schedule, context, pregame, out):
    games=json.loads(schedule.read_bytes())['games']
    years=(2023,2024,2025,2026)
    corpus,coverage,hashes={},{},{}
    for year in years:
        pbp=context/f'play_by_play_{year}.parquet'
        archive=pregame/f'predictions-{year}.csv.gz'
        with gzip.open(archive,'rt') as f:
            priors={r['game_id']:float(logit(np.clip(float(r['all_reference']),1e-6,1-1e-6)))
                    for r in csv.DictReader(f)}
        corpus[year],coverage[year]=collect(pbp,{g['game_id']:g for g in games if g['season']==year and g['status']=='final'},priors)
        hashes[year]=dict(pbp=digest(pbp.read_bytes()),pregame=digest(archive.read_bytes()))
    results={}
    for quarter in (False,True):
        name='quarter' if quarter else 'game'
        train=design(corpus[2023]|corpus[2024],quarter,8)
        x,y,ids,*_=design(corpus[2025],quarter,8)
        validation=[]
        for use,c in CANDIDATES:
            p=fit(train,use,c).predict_proba(subset(x,use))
            validation.append(dict(use_possession=use,c=c,metrics=score(y,p,ids)))
        selected=min((r for r in validation if r['use_possession']),key=lambda r:r['metrics']['log_loss'])
        record(out/f'{name}-selection.json',dict(candidates=validation,selected_possession=selected))
        final_train=design(corpus[2023]|corpus[2024]|corpus[2025],quarter,8)
        x,y,ids,close,late=design(corpus[2026],quarter,1)
        base=fit(final_train,False,1.).predict_proba(subset(x,False))
        model=fit(final_train,True,selected['c'])
        p=model.predict_proba(x)
        scaler,lr=model.steps[0][1],model.steps[1][1]
        record(out/f'{name}-possession-model.json',dict(config=[*CONFIG[:2],selected['c']],
            classes=lr.classes_.tolist(),mean=scaler.mean_.tolist(),scale=scaler.scale_.tolist(),
            coefficients=lr.coef_.tolist(),intercept=lr.intercept_.tolist(),use_possession=True))
        matched=fit(final_train,False,selected['c']).predict_proba(subset(x,False))
        groups={'all':np.ones(len(y),dtype=bool),'close':close,'close_late':close & late,'known_possession':x[:,-2]>0}
        results[name]={k:dict(baseline=score(y[m],base[m],ids[m]),possession=score(y[m],p[m],ids[m]),
                              paired_log_loss=paired_interval(y[m],ids[m],p[m],base[m]),
                              matched_c_baseline=score(y[m],matched[m],ids[m]),
                              matched_c_paired_log_loss=paired_interval(y[m],ids[m],p[m],matched[m]))
                       for k,m in groups.items()}
    record(out/'results.json',dict(training=[2023,2024],selection=2025,evaluation=2026,retrospective=True,
           coverage=coverage,hashes=hashes,schedule_sha256=digest(schedule.read_bytes()),
           replay_sha256=digest(Path('nba_event_replay.py').read_bytes()),results=results))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('schedule','context','pregame','out'):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    try:
        with threadpool_limits(limits=2):
            study(a.schedule,a.context,a.pregame,a.out)
    except Exception as exc:
        record(a.out/'failure.json',dict(error=str(exc),kind=type(exc).__name__))
        raise
