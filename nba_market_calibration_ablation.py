"""Compare calibration and basketball corrections to the market on earlier walk-forward dates."""
import argparse
from pathlib import Path

import numpy as np

from nba_early_market_features import FIRST,LAST,collect,evaluate,fit,player_ratings,read
from scipy.special import logit
from study_sources import digest,record

MODELS = {
    'raw_market':(),
    'calibrated_market':(0,1),
    'market_plus_score_time':(2,3),
    'calibrated_market_plus_score_time':(0,1,2,3),
}


def walk_forward(rows):
    dates=sorted({r['date'] for r in rows})
    if len(dates)<4 or dates[0]<FIRST or dates[-1]>LAST:
        raise ValueError('Only the registered earlier development window is eligible')
    prepared=[]
    for r in rows:
        score,remaining=r['features'][:2]
        prepared.append({**r,'features':[1.,float(logit(r['p_market'])),score,remaining]})
    # Use the same first three days as the earlier basketball feature study.
    # The generic ridge fitter centers features, so fit the intercept via the
    # explicit uncentered calibration columns below.
    forecasts=[]
    folds=[]
    for day in dates[3:]:
        training=[r for r in prepared if r['date']<day]
        target=[{**r,'predictions':{}} for r in prepared if r['date']==day]
        parameters={}
        for name, columns in MODELS.items():
            if name in ('raw_market','market_plus_score_time'):
                p,parameters[name]=fit(training,target,columns)
            else:
                p,parameters[name]=calibrate(training,target,columns)
            for row,value in zip(target,p,strict=True):
                row['predictions'][name]=float(value)
        forecasts.extend(target)
        folds.append(dict(at=day,train_through=max(r['date'] for r in training),
                          training_games=len({r['game_id'] for r in training}),parameters=parameters,
                          scores={m:evaluate(target,m) for m in MODELS}))
    return forecasts,folds


def calibrate(train,test,cols):
    """Regularize the intercept and market slope correction toward no change."""
    from scipy.optimize import minimize
    from scipy.special import expit
    from nba_early_market_features import sample_weight

    def array(rows):
        return np.array([r['features'] for r in rows])[:,list(cols)]
    x,xt=array(train),array(test)
    # Calibration columns retain their natural scale. Basketball features are
    # standardized from the current training prefix only.
    means,scales=np.zeros(x.shape[1]),np.ones(x.shape[1])
    if x.shape[1]>2:
        means[2:]=x[:,2:].mean(axis=0)
        scales[2:]=x[:,2:].std(axis=0)
        scales[scales==0]=1
    x=(x-means)/scales
    xt=(xt-means)/scales
    y=np.array([r['y'] for r in train])
    offset=logit([r['p_market'] for r in train])
    weights=sample_weight(train)

    def objective(beta):
        z=offset+x@beta
        return (np.sum(weights*(np.logaddexp(0,z)-y*z))+np.sum(beta**2)/2,
                x.T@(weights*(expit(z)-y))+beta)

    result=minimize(objective,np.zeros(x.shape[1]),jac=True,method='BFGS')
    if not result.success:
        raise ValueError(str(result.message))
    p=expit(logit([r['p_market'] for r in test])+xt@result.x)
    return p,dict(correction=result.x.tolist(),means=means.tolist(),scales=scales.tolist())


def run(args):
    ratings,sha=player_ratings(args.schedule,args.boxes,args.manifest)
    rows,gaps=collect(args.archive,args.predictions,args.books,ratings)
    disallowed=set()
    for path in args.exclude:
        d=read(path)
        disallowed.update(r['game_id'] for r in d['rows'])
    if disallowed.intersection(r['game_id'] for r in rows):
        raise ValueError('Earlier research overlaps excluded holdout or prior replay')
    predictions,folds=walk_forward(rows)
    scores={m:evaluate(predictions,m) for m in MODELS}
    record(args.out,dict(scope='Exploratory on retired early development dates, not independent strategy acceptance',
        training_span=[FIRST,LAST],fixed_ridge_penalty=1,folds=folds,scores=scores,predictions=predictions,
        player_box_sha256=sha,boundaries_sha256=digest((args.archive/'boundaries.json').read_bytes()),gaps=gaps))
    print(scores)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('archive','predictions','books','schedule','boxes','manifest','out'):
        parser.add_argument(name,type=Path)
    parser.add_argument('--exclude',type=Path,nargs='+',required=True)
    run(parser.parse_args())
