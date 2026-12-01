"""Compare fixed model families on a common, chronological event replay sample."""
import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np
from lightgbm import LGBMClassifier
from scipy.special import logit
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

from nba_event_models import arrays, collect, score
from study_sources import digest, record

SEED = 2711
CONFIG = (5, .5, 1.)
TREES = ('lightgbm', 'xgboost', 'forest')
CANDIDATES = ('logistic', *TREES, 'blend')


def models():
    common = dict(n_estimators=80, max_depth=5, random_state=SEED, n_jobs=2)
    return {
        'logistic': make_pipeline(StandardScaler(), LogisticRegression(max_iter=300)),
        'lightgbm': LGBMClassifier(**common, num_leaves=24, learning_rate=.06, verbosity=-1,
                                  deterministic=True, force_col_wise=True),
        'xgboost': XGBClassifier(**common, learning_rate=.06, tree_method='hist'),
        'forest': RandomForestClassifier(**common, min_samples_leaf=50),
    }


def fit(data):
    x,y,ids=data
    _,index,counts=np.unique(ids,return_inverse=True,return_counts=True)
    weights=len(y)/(len(counts)*counts[index])
    fitted=models()
    for name, model in fitted.items():
        if name=='logistic':
            # Match the previously published logistic regularization exactly.
            model.fit(x,y,logisticregression__sample_weight=1/counts[index])
        else:
            model.fit(x,y,sample_weight=weights)
    return fitted


def probabilities(fitted, x):
    probs={k:(m.booster_.predict(x,num_threads=2) if k=='lightgbm' else m.predict_proba(x))
           for k,m in fitted.items()}
    if probs['lightgbm'].ndim==1:
        p=probs['lightgbm']
        probs['lightgbm']=np.column_stack([1-p,p])
    probs['blend']=sum(probs[k] for k in ('logistic','lightgbm','xgboost'))/3
    return probs


def paired_interval(y, ids, candidate, baseline):
    _,index,counts=np.unique(ids,return_inverse=True,return_counts=True)
    rows=np.arange(len(y))
    delta=np.log(np.maximum(baseline[rows,y],1e-15))-np.log(np.maximum(candidate[rows,y],1e-15))
    per_game=np.bincount(index,weights=delta)/counts
    rng=np.random.default_rng(SEED)
    boot=per_game[rng.integers(len(per_game),size=(2000,len(per_game)))].mean(axis=1)
    return dict(delta=float(per_game.mean()), interval=np.quantile(boot,[.025,.975]).tolist())


def run(args):
    schedule=json.loads(args.schedule.read_bytes())['games']
    corpus,coverage,inputs={},{},{}
    for year in (2023,2024,2025,2026):
        path=args.context/f'play_by_play_{year}.parquet'
        prior=args.prior/f'predictions-{year}.csv.gz'
        with gzip.open(prior,'rt') as f:
            p={r['game_id']:float(logit(np.clip(float(r['all_reference']),1e-6,1-1e-6)))
               for r in csv.DictReader(f)}
        games={g['game_id']:g for g in schedule if g['season']==year and g['status']=='final'}
        corpus[year],coverage[year]=collect(path,games,p)
        inputs[year]=dict(pbp=digest(path.read_bytes()),prior=digest(prior.read_bytes()))
    results={}
    for quarter in (False,True):
        name='quarter' if quarter else 'game'
        train=arrays(corpus[2023]|corpus[2024],CONFIG,quarter,8)
        vx,vy,vi=arrays(corpus[2025],CONFIG,quarter,8)
        candidates=probabilities(fit(train),vx)
        validation={k:score(vy,p,vi) for k,p in candidates.items()}
        winner=min(CANDIDATES,key=lambda k:validation[k]['log_loss'])
        # Save decision before accessing the evaluation vectors.
        record(args.out/f'{name}-selection.json',dict(winner=winner,validation=validation,
               config=CONFIG,parameters={k:{param: ('NaN' if isinstance(value,float) and np.isnan(value) else value)
                              for param,value in m.get_params().items()}
                           for k,m in models().items() if k!='logistic'}))
        fitted=fit(arrays(corpus[2023]|corpus[2024]|corpus[2025],CONFIG,quarter,8))
        tx,ty,ti=arrays(corpus[2026],CONFIG,quarter,1)
        test=probabilities(fitted,tx)
        results[name]=dict(winner=winner,metrics={k:score(ty,p,ti) for k,p in test.items()},
                           paired_log_loss={k:paired_interval(ty,ti,p,test['logistic'])
                                            for k,p in test.items() if k!='logistic'})
        print(name,winner,flush=True)
    record(args.out/'results.json',dict(training=[2023,2024],selection=2025,evaluation=2026,
        evaluation_previously_used=True,coverage=coverage,inputs=inputs,results=results,
        schedule_sha256=digest(args.schedule.read_bytes()),code_sha256=digest(Path(__file__).read_bytes())))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('schedule','context','prior','out'):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    try:
        with threadpool_limits(limits=2):
            run(a)
    except Exception as exc:
        record(a.out/'failure.json',dict(error=str(exc),kind=type(exc).__name__))
        raise
