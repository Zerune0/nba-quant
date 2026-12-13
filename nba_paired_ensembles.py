"""Tune NBA boundary models and two-model probability ensembles on a chronological split."""
import argparse
import gzip
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from nba_advanced_period_models import GRID, event_vector, predictions
from nba_event_comparison import paired_interval
from nba_event_models import score
from nba_gam_margin_study import (FEATURES, GAM_GRID, RIDGE_GRID, VARIANCE_GRID,
    additive, collector, design, labels, margin_models, weights)
from nba_three_layer_depth import VARIANTS, build
from study_sources import digest, record, save

MIXES=(.1,.25,.5,.75,.9)
DIRECT=('logistic','forest','lightgbm','xgboost','gru')


def pool(first,second,weight):
    return weight*first+(1-weight)*second


def collect():
    corpus,observer=collector()
    ticks={}
    def observe(year,target,checkpoint,gid,state,label,blocks,sides,rotations,elapsed,ratings,plays,states):
        if checkpoint!='boundary' or state['period']>3:
            return
        observer(year,target,checkpoint,gid,state,label,blocks,sides,rotations,elapsed,ratings,plays,states)
        ticks[year,gid,state['period']]=event_vector(state['recent_events'])
    return corpus,ticks,observe


def tensors(rows,ticks,year_by_id,target):
    ids=np.asarray([r[0] for r in rows])
    events=np.stack([ticks[year_by_id[r[0]],r[0],r[1]] for r in rows])
    lead=np.zeros(len(rows))
    margin=np.zeros(len(rows))
    return design(rows,FEATURES),events,labels(rows)[0],ids,lead,margin


def logistic(rows,test,columns,setting):
    model=make_pipeline(StandardScaler(),LogisticRegression(C=setting,max_iter=500))
    model.fit(design(rows,columns),labels(rows)[0],logisticregression__sample_weight=weights(rows))
    return model.predict_proba(design(test,columns))


def rank(y,ids,p):
    return score(y,p,ids)['log_loss']


def tune(target,early,validation,ticks,year_by_id):
    y,ids=labels(validation)
    fit=sum(early,[])
    train_tensor=tensors(fit,ticks,year_by_id,target)
    val_tensor=tensors(validation,ticks,year_by_id,target)
    candidates={}
    for kind in ('baseline','rotation_recent','current_lineup'):
        candidates[kind]=[(c,logistic(fit,validation,VARIANTS[kind],c)) for c in GRID['logistic']]
    for method in DIRECT:
        print(target,'select',method,flush=True)
        candidates[method]=[(setting,predictions(method,setting,train_tensor,val_tensor,target))
                            for setting in GRID[method]]
    if target=='game':
        for name,player in [('gam',False),('gam_players',True)]:
            candidates[name]=[(c,additive(fit,validation,c,player)) for c in GAM_GRID]
    else:
        distribution=[((ridge,scale),margin_models(early,validation,ridge,scale))
                      for ridge in RIDGE_GRID for scale in VARIANCE_GRID]
        candidates['conditional_margin']=[(key,p['conditional_margin']) for key,p in distribution]
        candidates['constant_margin']=[(key,p['constant_margin']) for key,p in distribution if key[1]==1.]
    selected={}
    probabilities={}
    for name,settings in candidates.items():
        scored=[dict(setting=key,**score(y,p,ids)) for key,p in settings]
        index=min(range(len(scored)),key=lambda i:scored[i]['log_loss'])
        selected[name]=dict(setting=settings[index][0],trials=scored)
        probabilities[name]=settings[index][1]
    return selected,probabilities


def refit(target,folds,test,ticks,year_by_id,selections):
    train=sum(folds,[])
    x,v=(tensors(r,ticks,year_by_id,target) for r in (train,test))
    fitted={}
    for model,data in selections.items():
        setting=data['setting']
        if model in DIRECT:
            p=predictions(model,setting,x,v,target)
        elif model in VARIANTS:
            p=logistic(train,test,VARIANTS[model],setting)
        elif model.startswith('gam'):
            p=additive(train,test,setting,model=='gam_players')
        else:
            p=margin_models(folds,test,*setting)[model]
        fitted[model]=p
    return fitted


def pair_search(val_probs,validation):
    y,ids=labels(validation)
    search={}
    for first,second in combinations(sorted(val_probs),2):
        a,b=val_probs[first],val_probs[second]
        trials=[dict(weight=w,**score(y,pool(a,b,w),ids)) for w in MIXES]
        selected=min(trials,key=lambda trial:trial['log_loss'])
        search[f'{first}+{second}']=dict(weight=selected['weight'],validation=selected,trials=trials)
    return search


def compare_pairs(search,test,test_probs,val_probs,validation):
    y,ids=labels(test)
    vy,vids=labels(validation)
    row_weights=weights(test)
    report={}
    for pair,entry in search.items():
        first,second=pair.split('+')
        a,b=test_probs[first],test_probs[second]
        best=min((first,second),key=lambda m:rank(vy,vids,val_probs[m]))
        p=pool(a,b,entry['weight'])
        one,two=a.argmax(1),b.argmax(1)
        report[pair]=dict(weight=entry['weight'],reference=best,selected=score(y,p,ids),
            equal_weight=score(y,pool(a,b,.5),ids),paired=paired_interval(y,ids,p,test_probs[best]),
            disagreement=float(np.average(one!=two,weights=row_weights)),
            first_only_correct=float(np.average((one==y)&(two!=y),weights=row_weights)),
            second_only_correct=float(np.average((two==y)&(one!=y),weights=row_weights)))
    return report


def run(corpus,ticks,out):
    report,audit={},{}
    for target in ('game','next_period'):
        folds=[corpus[y,target] for y in (2023,2024,2025,2026)]
        mapping={r[0]:year for year,rows in zip((2023,2024,2025,2026),folds,strict=True) for r in rows}
        selected,validation=tune(target,folds[:2],folds[2],ticks,mapping)
        pairs=pair_search(validation,folds[2])
        winner=min(pairs,key=lambda k:pairs[k]['validation']['log_loss'])
        vy,vids=labels(folds[2])
        best_single=min(validation,key=lambda k:rank(vy,vids,validation[k]))
        record(out/f'{target}-validation.json',dict(single=selected,pairs=pairs,selected_pair=winner,
            best_single=best_single))
        test=folds[3]
        fitted=refit(target,folds[:3],test,ticks,mapping,selected)
        y,ids=labels(test)
        for name,p in fitted.items():
            if not np.isfinite(p).all() or not np.allclose(p.sum(1),1.,atol=1e-6) or (p<0).any():
                raise ValueError('Invalid probability: '+name)
        pair_report=compare_pairs(pairs,test,fitted,validation,folds[2])
        first,second=winner.split('+')
        winner_probs=pool(fitted[first],fitted[second],pairs[winner]['weight'])
        report[target]=dict(singles={k:score(y,p,ids) for k,p in fitted.items()},pairs=pair_report,
            selected_pair=winner,best_single=best_single,
            selected_vs_best=paired_interval(y,ids,winner_probs,fitted[best_single]))
        if target=='game':
            close=np.asarray([r[1]<=2 and abs(r[3])<=5 for r in test])
            report[target]['first_half_close']=dict(
                ensemble=score(y[close],winner_probs[close],ids[close]),
                best_single=score(y[close],fitted[best_single][close],ids[close]),
                paired=paired_interval(y[close],ids[close],winner_probs[close],fitted[best_single][close]))
        audit[target]=[dict(game_id=r[0],period=r[1],margin=r[3],label=r[4],
                          **{k:p[i].tolist() for k,p in fitted.items()}) for i,r in enumerate(test)]
        print(target,winner,best_single,flush=True)
    return report,audit


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ('schedule','context','players','pregame','out'):
        parser.add_argument(k,type=Path)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    corpus,ticks,observer=collect()
    try:
        with threadpool_limits(limits=2):
            _,coverage,inputs=build(args.schedule,args.context,args.players,args.pregame,observer=observer)
            result,audit=run(corpus,ticks,args.out)
        save(args.out/'predictions.json.gz',gzip.compress(json.dumps(audit,separators=(',',':')).encode(),mtime=0))
        record(args.out/'results.json',dict(results=result,inputs=inputs,coverage=coverage,
            schedule_sha256=digest(args.schedule.read_bytes()),code_sha256=digest(Path(__file__).read_bytes())))
    except Exception as exc:
        record(args.out/'failure.json',dict(type=type(exc).__name__,message=str(exc)))
        raise
