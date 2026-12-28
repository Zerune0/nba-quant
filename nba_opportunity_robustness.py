"""Conservative probability shrinkage and expected fill-size diagnostics on retired data."""
import argparse
from pathlib import Path
import numpy as np
from scipy.special import logit, expit
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from nba_early_market_features import evaluate, sample_weight, read
from nba_market_opportunity_study import CUTOFF, EXPERTS, residual
from study_sources import digest, record

RECIPES=('market','offset_25','offset_50','offset_75','sports_10','sports_25','sports_50')


def probabilities(recipe,train,test):
    market=np.array([r['p_market'] for r in test]); logits=logit(np.clip(market,.005,.995))
    if recipe=='market':return market
    family,weight=recipe.split('_');weight=float(weight)/100
    if family=='offset':expert=residual('offset',train,test)
    else:expert=np.array([np.mean([r['predictions'][k] for k in EXPERTS]) for r in test])
    return expit(logits+weight*(logit(np.clip(expert,.005,.995))-logits))


def metric(rows,p):return evaluate([{**r,'predictions':{'value':float(v)}} for r,v in zip(rows,p)],'value')


def quantity(train,test,method):
    x=np.array([r['features'] for r in train]);y=np.array([r['fill_fraction'] for r in train]);w=sample_weight(train)
    if method=='ridge':m=make_pipeline(StandardScaler(),Ridge(alpha=25.));m.fit(x,y,ridge__sample_weight=w)
    else:m=RandomForestRegressor(n_estimators=60,max_depth=3,min_samples_leaf=20,random_state=2711,n_jobs=1);m.fit(x,y,sample_weight=w)
    return np.clip(m.predict(np.array([r['features'] for r in test])),0,1)


def main(args):
    rows=read(args.forecasts)['predictions'];probes=read(args.probes)['rows'];early=[r for r in rows if r['date']<=CUTOFF];later=[r for r in rows if r['date']>CUTOFF];p_early=[r for r in probes if r['date']<=CUTOFF];p_later=[r for r in probes if r['date']>CUTOFF];days=sorted({r['date'] for r in early})[1:];val=[r for r in early if r['date'] in days];scores={}
    for recipe in RECIPES:
        pred=[]
        for day in days:pred.extend(probabilities(recipe,[r for r in early if r['date']<day],[r for r in val if r['date']==day]))
        scores[recipe]=metric(val,pred)
    choice=min(RECIPES,key=lambda n:scores[n]['log_loss']); q_scores={}
    for method in ('ridge','forest'):
        pp=[];yy=[];ww=[]
        for day in days:
            test=[r for r in p_early if r['date']==day];pp.extend(quantity([r for r in p_early if r['date']<day],test,method));yy.extend(r['fill_fraction'] for r in test);ww.extend(sample_weight(test))
        q_scores[method]=float(np.average(abs(np.array(yy)-pp),weights=ww))
    q_choice=min(q_scores,key=q_scores.get)
    lock=dict(scope='Post-failure exploratory robustness; earlier-days selection, later dates already explored',recipe=choice,quantity=q_choice,recipe_validation=scores,quantity_validation_mae=q_scores,training_through=CUTOFF,forecasts_sha256=digest(args.forecasts.read_bytes()),probes_sha256=digest(args.probes.read_bytes()),orders_submitted=0);record(args.lock,lock)
    q=quantity(p_early,p_later,q_choice);y=np.array([r['fill_fraction'] for r in p_later]);w=sample_weight(p_later);constant=np.average([r['fill_fraction'] for r in p_early],weights=sample_weight(p_early));
    result=dict(scope=lock['scope'],lock_sha256=digest(args.lock.read_bytes()),later={n:metric(later,probabilities(n,early,later)) for n in RECIPES},quantity_later=dict(mae=float(np.average(abs(q-y),weights=w)),constant_mae=float(np.average(abs(constant-y),weights=w)),predicted_mean=float(np.average(q,weights=w)),actual_mean=float(np.average(y,weights=w))),orders_submitted=0);record(args.out,result);print(choice,result['later'][choice],result['quantity_later'])

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('forecasts','probes','lock','out'):p.add_argument(k,type=Path)
    main(p.parse_args())
