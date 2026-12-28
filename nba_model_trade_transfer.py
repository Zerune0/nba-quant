"""Transfer all historical model families into early native-book development replay."""
import argparse
import csv
import gzip
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import expit, softmax
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from nba_advanced_period_models import predictions, vectors, same_game_weights
from nba_early_market_features import collect, read
from nba_event_models import features, score
from nba_forecast import EloState
from nba_learning_model_suite import model, compact
from nba_three_layer import build
from study_sources import digest, record


def prior_schedule(games):
    state=EloState(); out={}
    for _,group in groupby(sorted((g for g in games if g['status']=='final' and g['date']<='2026-11-01'),key=lambda g:(g['date'],g['game_id'])),key=lambda g:g['date']):
        daily=list(group)
        for g in daily: out[g['game_id']]=state.predict_home(g)
        state.fit(daily)
    return out


def exposure(g, rotations):
    result=Counter()
    for team,sign in ((g['home'],1),(g['away'],-1)):
        past=Counter()
        for roster in rotations[team]: past.update({str(p):m for p,m in roster.items()})
        total=sum(past.values())
        if total:
            for pid,m in past.items(): result[pid]+=sign*5*m/total
    return dict(result)


def player_hierarchy(train,test,weights,scale):
    # Gaussian priors on individual player coefficients with fixed group scale.
    encoder=DictVectorizer(); a=encoder.fit_transform([weights[g] for g in train[3]])*scale; b=encoder.transform([weights[g] for g in test[3]])*scale
    sc=StandardScaler().fit(compact(train)); a=sparse.hstack((sc.transform(compact(train)),a),format='csr'); b=sparse.hstack((sc.transform(compact(test)),b),format='csr')
    w=same_game_weights(train[3]); m=LogisticRegression(C=.1,max_iter=500);m.fit(a,train[2],sample_weight=w)
    prob=m.predict_proba(a)[:,1]; precision=10+np.asarray(a.power(2).T@(w*prob*(1-prob))).ravel()
    variance=np.asarray(b.power(2)@(1/precision)).ravel(); p=expit(m.decision_function(b)/np.sqrt(1+np.pi*variance/8))
    return np.c_[1-p,p],len(encoder.feature_names_)


def fuse(val,test,vp,tp):
    names=list(vp); va=np.stack([vp[n] for n in names],axis=1); te=np.stack([tp[n] for n in names],axis=1)
    w=same_game_weights(val[3]); stack=LogisticRegression(C=.1,max_iter=500);stack.fit(va.reshape(len(va),-1),val[2],sample_weight=w)
    z=np.c_[np.ones(len(va)),val[0][:,:2]]; tz=np.c_[np.ones(len(te)),test[0][:,:2]]; actual=va[np.arange(len(va)),:,val[2]]
    def objective(beta):
        gate=softmax(z@beta.reshape(z.shape[1],-1),axis=1); p=np.clip((gate*actual).sum(1),1e-8,1); return -np.sum(w*np.log(p))+.5*np.dot(beta,beta)
    fit=minimize(objective,np.zeros(z.shape[1]*len(names)),method='L-BFGS-B')
    return {'stacking':stack.predict_proba(te.reshape(len(te),-1)), 'mixture_of_experts':(softmax(tz@fit.x.reshape(z.shape[1],-1),axis=1)[:,:,None]*te).sum(1)},dict(experts=names,stacking_coefficients=stack.coef_.tolist(),stacking_intercept=stack.intercept_.tolist(),gate_coefficients=fit.x.tolist(),gate_converged=bool(fit.success))


def main(args):
    games=read(args.schedule)['games']; teams={g['game_id']:(g['home'],g['away']) for g in games}; priors=prior_schedule(games); exposures={}
    with gzip.open(args.archive/'prior.csv.gz','rt') as handle: early={r['game_id']:float(r['selected_platt']) for r in csv.DictReader(handle)}
    prior_diff=max(abs(priors[g]-p) for g,p in early.items()); priors.update(early)
    def observe(g,rotations): exposures[g['game_id']]=exposure(g,rotations)
    corpus,coverage,hashes=build(args.schedule,args.context,args.players,args.pregame,expanded=True,comparison=True,years=(2023,2024,2025,2026,2027),prior_override=priors,rotation_observer=observe,through='2026-11-01')
    boundary={(r[0],int(r[1][1])):r for r in corpus[2027]['boundary']}
    misses=[]
    def context(g,states):
        s=states[-1]; key=(g['game_id'],s['period']); r=boundary.get(key)
        if r is None or r[6]!=s['score'][0]-s['score'][1]:
            misses.append(dict(game_id=key[0],period=key[1],reason='historical_boundary_missing_or_score_differs'));return {'compatible':False}
        # Current-game statistics and sequence come from the verified ESPN prefix.
        quarters={p['period']:p['period_score'][0]-p['period_score'][1] for p in states if p['seconds_left']==0 and p['event_kind'] in ('end period','end game')}
        if not all(q in quarters for q in range(1,s['period']+1)):
            misses.append(dict(game_id=key[0],period=key[1],reason='prefix_quarter_missing'));return {'compatible':False}
        period=features(s,r[1][0],5,.5,False)+[r[2][-5],*((list(quarters[q] for q in range(1,s['period']+1))+[0]*4)[:4])]
        return {'compatible':True,'model_row':(r[0],r[1],period,r[3],r[4],r[5],r[6],r[7],r[8],s['recent_events'])}
    rows,gaps=collect(args.archive,args.archive/'prior.csv.gz',args.archive/'books',{},context_features=context)
    excluded={r['game_id'] for r in read(args.holdout)['rows']}|set(read(args.previous)['expanded_coverage_delay_scenarios']['5']['combined']['planned_games'])
    if {r['game_id'] for r in rows}&excluded: raise ValueError('Reserved game overlap')
    rows=[r for r in rows if r['compatible']]; rows.sort(key=lambda r:(r['date'],r['game_id'],r['period']))
    if not rows: raise ValueError('No comparable archived checkpoints')
    train=vectors(corpus[2023]['boundary']+corpus[2024]['boundary'],'game'); val=vectors(corpus[2025]['boundary'],'game'); fit=vectors(sum((corpus[y]['boundary'] for y in (2023,2024,2025,2026)),[]),'game'); test=vectors([r['model_row'] for r in rows],'game')
    if not np.array_equal(test[2],np.array([r['y'] for r in rows])): raise ValueError('Settlement disagrees with score')
    old=read(args.advanced); new=read(args.learning)['results']['game']['selection']; vp={};tp={};selections={}
    for name,spec in {**old,**new}.items():
        setting=spec['setting']; fn=(lambda a,b:predictions(name,setting,a,b,'game')) if name in old else (lambda a,b:model(name,setting,a,b,'game',teams))
        vp[name]=fn(train,val);tp[name]=fn(fit,test);selections[name]=setting;print(name,score(test[2],tp[name],test[3]),flush=True)
    choices=[]
    for scale in (.25,1.,4.):
        p,n=player_hierarchy(train,val,exposures,scale); choices.append((score(val[2],p,val[3]),scale,p,n))
    best=min(choices,key=lambda x:x[0]['log_loss']);vp['player_hierarchy']=best[2];tp['player_hierarchy'],n=player_hierarchy(fit,test,exposures,best[1]);selections['player_hierarchy']={'scale':best[1],'players':n,'trials':[dict(scale=x[1],**x[0]) for x in choices]}
    fused,gating=fuse(val,test,vp,tp);tp.update(fused)
    for i,r in enumerate(rows):
        r.pop('model_row');r['predictions']={'market':r['p_market'],**{k:float(p[i,1]) for k,p in tp.items()}}
    record(args.out,dict(scope='All model market transfer; early development only; fixed historical settings and Elo harmonization',coverage=coverage,source_hashes=hashes,schedule_sha256=digest(args.schedule.read_bytes()),prior_receipt_sha256=digest((args.archive/'prior.csv.gz').read_bytes()),prior_max_difference=prior_diff,selected=selections,gating=gating,gaps=gaps+misses,predictions=rows,orders_submitted=0))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('schedule','context','players','pregame','archive','advanced','learning','holdout','previous','out'):p.add_argument(k,type=Path)
    a=p.parse_args()
    with threadpool_limits(limits=2):main(a)
