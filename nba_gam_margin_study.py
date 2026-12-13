"""Compare additive full-game probabilities and conditional next-period margin distributions."""
import argparse
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.special import ndtr
from sklearn.linear_model import GammaRegressor, LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler
from threadpoolctl import threadpool_limits

from nba_event_comparison import paired_interval
from nba_event_models import score
from nba_three_layer_depth import build
from study_sources import digest, record, save

FEATURES = ('base','eff','recent','lineup')
GAM_GRID = (.01,.1,1.)
RIDGE_GRID = (10.,100.,1000.)
VARIANCE_GRID = (1.,10.,100.)


def collector():
    corpus = defaultdict(list)
    def observe(year,target,checkpoint,gid,state,label,blocks,sides,rotations,elapsed,ratings,plays,states):
        q = state['period']
        margin = state['score'][0]-state['score'][1]
        remaining_margin = None
        if target=='next_period':
            if q>3:
                return
            ends=[s for s in states if s['period']==q+1 and s['seconds_left']==0
                  and s['event_kind'] in ('end period','end game')]
            end=ends[-1]
            remaining_margin=end['period_score'][0]-end['period_score'][1]
            if int(remaining_margin>0)+int(remaining_margin>=0)!=label:
                raise ValueError('Next-period label differs from signed margin')
        corpus[year,target].append((gid,q,checkpoint,margin,label,remaining_margin,blocks))
    return corpus,observe


def weights(rows):
    frequencies=Counter(r[0] for r in rows)
    n=len(rows)/len(frequencies)
    return np.asarray([n/frequencies[r[0]] for r in rows])


def design(rows, features):
    return np.asarray([sum((row[6][f] for f in features),[]) for row in rows])


def labels(rows):
    return np.asarray([r[4] for r in rows]),np.asarray([r[0] for r in rows])


def logistic(train, test, features):
    p=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=500))
    p.fit(design(train,features),labels(train)[0],logisticregression__sample_weight=weights(train))
    return p.predict_proba(design(test,features))


def additive_design(train, test):
    # Each smooth contributes additively. The margin-time term allows a point
    # of lead to have a different effect as the clock runs down.
    spline=SplineTransformer(n_knots=5,degree=3,include_bias=False,extrapolation='constant')
    tx,vx=(design(rows,('base',)) for rows in (train,test))
    spline.fit(tx[:,:3])
    def transform(x):
        smooth=spline.transform(x[:,:3])
        time_only=smooth[:,2*(smooth.shape[1]//3):]
        return np.column_stack((smooth,x[:,3],time_only*x[:,1,None]))
    return transform(tx),transform(vx)


def additive(train, test, setting, player=False):
    x,v=additive_design(train,test)
    if player:
        x=np.column_stack((x,design(train,FEATURES[1:])))
        v=np.column_stack((v,design(test,FEATURES[1:])))
    m=make_pipeline(StandardScaler(),LogisticRegression(C=setting,max_iter=500))
    m.fit(x,labels(train)[0],logisticregression__sample_weight=weights(train))
    return m.predict_proba(v)


def mean_model(rows, alpha):
    model=make_pipeline(StandardScaler(),Ridge(alpha=alpha))
    return model.fit(design(rows,FEATURES),[r[5] for r in rows],ridge__sample_weight=weights(rows))


def residuals(folds, alpha):
    rows, errors=[],[]
    history=[]
    for fold in folds:
        if history:
            prior=mean_model(history,alpha)
            errors.extend(np.asarray([r[5] for r in fold])-prior.predict(design(fold,FEATURES)))
            rows.extend(fold)
        history=history+fold
    return rows,np.asarray(errors)


def distribution_probability(mean, sigma):
    away=ndtr((-.5-mean)/sigma)
    home=ndtr((mean-.5)/sigma)
    return np.column_stack((away,np.maximum(0.,1-away-home),home))


def margin_models(folds, test, ridge, variance):
    train=sum(folds,[])
    center=mean_model(train,ridge).predict(design(test,FEATURES))
    calibration,error=residuals(folds,ridge)
    weight=weights(calibration)
    squared=np.maximum(error**2,1.)
    constant=np.sqrt(np.average(squared,weights=weight))
    scale=make_pipeline(StandardScaler(),GammaRegressor(alpha=variance,max_iter=500))
    scale.fit(design(calibration,FEATURES),squared,gammaregressor__sample_weight=weight)
    sigma=np.sqrt(np.clip(scale.predict(design(test,FEATURES)),1.,1600.))
    return {'constant_margin':distribution_probability(center,constant),
            'conditional_margin':distribution_probability(center,sigma)}


def metrics(rows, probabilities, reference):
    y,ids=labels(rows)
    for p in probabilities.values():
        if not np.isfinite(p).all() or not np.allclose(p.sum(1),1.,rtol=0,atol=1e-12):
            raise ValueError('Invalid model distribution')
    return dict(scores={k:score(y,p,ids) for k,p in probabilities.items()},
                paired={k:paired_interval(y,ids,p,probabilities[reference])
                        for k,p in probabilities.items() if k!=reference})


def run(corpus):
    result,evidence={},{}
    for target in ('game','next_period'):
        early=[corpus[y,target] for y in (2023,2024)]
        valid=corpus[2025,target]
        test=corpus[2026,target]
        train=early+[valid]
        y,ids=labels(valid)
        if target=='game':
            trials={str(c):score(y,additive(sum(early,[]),valid,c),ids) for c in GAM_GRID}
            selected=float(min(trials,key=lambda k:trials[k]['log_loss']))
            reference='linear_baseline'
            models=dict(linear_baseline=logistic(sum(train,[]),test,('base',)),
                        linear_players=logistic(sum(train,[]),test,FEATURES),
                        gam=additive(sum(train,[]),test,selected),
                        gam_players=additive(sum(train,[]),test,selected,True))
        else:
            trials={}
            for ridge in RIDGE_GRID:
                for variance in VARIANCE_GRID:
                    p=margin_models(early,valid,ridge,variance)['conditional_margin']
                    trials[ridge,variance]=score(y,p,ids)
            selected=min(trials,key=lambda k:trials[k]['log_loss'])
            reference='logistic_players'
            models=dict(logistic_players=logistic(sum(train,[]),test,FEATURES),
                        **margin_models(train,test,*selected))
            trials={f'{a:g},{b:g}':v for (a,b),v in trials.items()}
        groups={}
        for checkpoint in sorted({r[2] for r in test}):
            criteria={checkpoint:lambda r:r[2]==checkpoint}
            if target=='game':
                criteria[f'{checkpoint}:first_half_close']=lambda r:r[2]==checkpoint and r[1]<=2 and abs(r[3])<=5
            for name,keep in criteria.items():
                indices=[i for i,r in enumerate(test) if keep(r)]
                groups[name]=metrics([test[i] for i in indices],{k:p[indices] for k,p in models.items()},reference)
        if target=='game':
            for name,subset in groups.items():
                keep=[i for i,r in enumerate(test) if r[2]==name.split(':')[0] and
                      (':' not in name or (r[1]<=2 and abs(r[3])<=5))]
                y,ids=labels([test[i] for i in keep])
                subset['paired']['gam_players_vs_linear_players']=paired_interval(y,ids,models['gam_players'][keep],
                    models['linear_players'][keep])
        result[target]=dict(selected=selected,validation=trials,metrics=groups)
        evidence[target]=[dict(game_id=r[0],period=r[1],checkpoint=r[2],margin=r[3],label=r[4],
                       forecasts={name:p[i].tolist() for name,p in models.items()}) for i,r in enumerate(test)]
        print('Scored',target,selected,flush=True)
    return result,evidence


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('schedule','context','players','pregame','out'):
        parser.add_argument(key,type=Path)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    corpus,observer=collector()
    try:
        with threadpool_limits(limits=2):
            _,coverage,sources=build(args.schedule,args.context,args.players,args.pregame,observer=observer)
            metrics_out,predictions=run(corpus)
        record(args.out/'results.json',dict(metrics=metrics_out,coverage=coverage,historical_inputs=sources,
            schedule_sha256=digest(args.schedule.read_bytes()),source_code_sha256=digest(Path(__file__).read_bytes())))
        save(args.out/'predictions.json.gz',gzip.compress(json.dumps(predictions,separators=(',',':')).encode(),mtime=0))
    except Exception as exc:
        record(args.out/'failure.json',dict(type=type(exc).__name__,message=str(exc)))
        raise
