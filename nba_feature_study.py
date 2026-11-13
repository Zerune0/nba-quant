"""Exploratory pregame rest/form feature study. Does not modify production forecasts."""
import argparse
import hashlib
import json
import math
import random
from collections import defaultdict, deque
from datetime import date, datetime, timezone
from itertools import groupby
from pathlib import Path
from bdl_data import write_json
from nba_forecast import EloState
from nba_games import ET, validate_games
from nba_calibration import sigmoid, logit, loss
from nba_elo_baseline import metrics

FEATURES=('intercept','elo_logit','rest_difference_capped','last10_margin_difference','back_to_back_difference','neutral')


def feature_stream(games):
    state=EloState();margins=defaultdict(lambda:deque(maxlen=10));last={};seasons={};rows=[]
    for day,group in groupby(sorted(games,key=lambda g:(g['date'],g['game_id'])),key=lambda g:g['date']):
        daily=list(group);today=date.fromisoformat(day)
        teams=[g[t] for g in daily for t in ('home','away')]
        if len(teams)!=len(set(teams)):raise ValueError('Team appears twice on one date')
        for game in daily:
            home,away=game['home'],game['away']
            for team in (home,away):
                if seasons.get(team)!=game['season']: margins[team].clear()
                seasons[team]=game['season']
            rest={t:min(14,(today-date.fromisoformat(last[t])).days) if t in last else 3 for t in (home,away)}
            if any(v<1 for v in rest.values()):raise ValueError('Team appears twice on one date or chronology is invalid')
            mean=lambda t:sum(margins[t])/len(margins[t]) if margins[t] else 0.
            p=state.predict_home(game)
            x=[1.,logit(p),(min(rest[home],4)-min(rest[away],4))/3,
               (mean(home)-mean(away))/20,float(rest[home]==1)-float(rest[away]==1),float(game.get('neutral') is True)]
            rows.append(dict(game_id=game['game_id'],date=day,season=game['season'],features=x,
                             raw_probability=p,result=int(game['home_score']>game['away_score'])))
        # Nothing from a day's results is used until all of that day's features have been made.
        state.fit(daily)
        for game in daily:
            margin=game['home_score']-game['away_score']
            margins[game['home']].append(margin);margins[game['away']].append(-margin)
            last[game['home']]=last[game['away']]=day
    return rows


def solve(matrix,vector):
    n=len(vector);a=[list(row)+[v] for row,v in zip(matrix,vector)]
    for i in range(n):
        pivot=max(range(i,n),key=lambda k:abs(a[k][i]))
        a[i],a[pivot]=a[pivot],a[i]
        if abs(a[i][i])<1e-12:raise ValueError('Ill-conditioned logistic Hessian')
        denominator=a[i][i];a[i]=[v/denominator for v in a[i]]
        for j in range(n):
            if j!=i:
                factor=a[j][i];a[j]=[v-factor*w for v,w in zip(a[j],a[i])]
    return [a[i][-1] for i in range(n)]


def fit(rows,indices,ridge=.001):
    if len(rows)<100 or min(sum(r['result']==c for r in rows) for c in (0,1))<10:
        raise ValueError('Insufficient fitting data')
    if not indices or len(set(indices))!=len(indices) or any(k not in range(len(FEATURES)) for k in indices):
        raise ValueError('Invalid feature indices')
    if not math.isfinite(ridge) or ridge<=0:raise ValueError('Positive finite ridge required')
    if any(r['result'] not in (0,1) or any(not math.isfinite(v) for v in r['features']) for r in rows):
        raise ValueError('Invalid fitting values')
    n=len(rows);d=len(indices)
    means=[sum(r['features'][k] for r in rows)/n if k!=0 else 0. for k in indices]
    scales=[math.sqrt(sum((r['features'][k]-m)**2 for r in rows)/n) if k!=0 else 1. for k,m in zip(indices,means)]
    scales=[s if s>1e-9 else 1. for s in scales]
    x=[[(r['features'][k]-m)/s for k,m,s in zip(indices,means,scales)] for r in rows]
    prior=[0.]*d
    if 0 in indices and 1 in indices:
        prior[indices.index(0)]=means[indices.index(1)];prior[indices.index(1)]=scales[indices.index(1)]
    beta=list(prior)
    dot=lambda a,b:sum(v*w for v,w in zip(a,b))
    def objective(b):
        loss=0.
        for z,r in zip(x,rows):
            v=dot(z,b);loss+=max(v,0)+math.log1p(math.exp(-abs(v)))-r['result']*v
        return loss/n+ridge/2*sum((v-w)**2 for v,w in zip(b,prior))
    for iteration in range(100):
        gradient=[ridge*(b-p) for b,p in zip(beta,prior)]
        hessian=[[ridge if i==j else 0. for j in range(d)] for i in range(d)]
        for z,r in zip(x,rows):
            p=sigmoid(dot(z,beta));error=p-r['result'];weight=p*(1-p)
            for i in range(d):
                gradient[i]+=error*z[i]/n
                for j in range(d):hessian[i][j]+=weight*z[i]*z[j]/n
        if max(map(abs,gradient))<1e-8:
            return dict(indices=indices,features=[FEATURES[k] for k in indices],means=means,scales=scales,
                        coefficients=beta,ridge=ridge,iterations=iteration,converged=True,fit_games=n,
                        maximum_absolute_gradient=max(map(abs,gradient)),gradient_tolerance=1e-8)
        delta=solve(hessian,gradient);step=1.;before=objective(beta)
        for _ in range(30):
            candidate=[b-step*v for b,v in zip(beta,delta)]
            if objective(candidate)<=before-1e-4*step*dot(gradient,delta):beta=candidate;break
            step/=2
        else:raise ValueError('Feature-model line search failed')
    raise ValueError('Feature model failed to converge')


def predict(row,model):
    z=[(row['features'][k]-m)/s for k,m,s in zip(model['indices'],model['means'],model['scales'])]
    return sigmoid(sum(v*w for v,w in zip(z,model['coefficients'])))


def paired_uncertainty(rows,control,candidate,repetitions=1000):
    groups=defaultdict(list)
    for row in rows:groups[row['date']].append(row)
    if len(groups)<20:raise ValueError('Need at least twenty test dates')
    rng=random.Random(20261113);output={}
    for kind in ('brier','log_loss'):
        sums=[(len(group),sum(loss(predict(r,candidate),r['result'],kind)-
                             loss(predict(r,control),r['result'],kind) for r in group)) for group in groups.values()]
        samples=[]
        for _ in range(repetitions):
            chosen=[sums[rng.randrange(len(sums))] for _ in sums]
            samples.append(sum(s for _,s in chosen)/sum(n for n,_ in chosen))
        samples.sort()
        output[kind]=dict(delta_candidate_minus_control=sum(s for _,s in sums)/sum(n for n,_ in sums),
                          percentile_95=[samples[int(.025*(repetitions-1))],samples[int(.975*(repetitions-1))]])
    return dict(repetitions=repetitions,seed=20261113,date_clusters=len(groups),metrics=output,
                note='Exploratory paired dates; no between-date dependence, model selection or refitting adjustment.')


def assess(rows):
    train=[r for r in rows if 2024<=r['season']<=2025]
    test=[r for r in rows if r['season']>=2026]
    if not train or not test or max(r['date'] for r in train)>=min(r['date'] for r in test):
        raise ValueError('Chronological fitting/test windows are missing or overlapping')
    control=fit(train,[0,1]);full=fit(train,list(range(len(FEATURES))))
    pairs=lambda model:[(predict(r,model),r['result']) for r in test]
    result=dict(exploratory=True,prior_test_results_already_viewed=True,train_games=len(train),
                fit_start=min(r['date'] for r in train),fit_end=max(r['date'] for r in train),
                test_start=min(r['date'] for r in test),test_end=max(r['date'] for r in test),
                raw_elo=metrics([(r['raw_probability'],r['result']) for r in test]),
                same_window_logistic_control=metrics(pairs(control)),rest_form_candidate=metrics(pairs(full)),
                control_parameters=control,candidate_parameters=full,
                paired_uncertainty=paired_uncertainty(test,control,full),
                default_model_changed=False,orders_submitted=0)
    result['by_season']={str(s):dict(control=metrics([(predict(r,control),r['result']) for r in test if r['season']==s]),
                                       candidate=metrics([(predict(r,full),r['result']) for r in test if r['season']==s]))
                         for s in sorted({r['season'] for r in test})}
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--games',type=Path,default=Path('data/sdv/games.json'))
    p.add_argument('--output',type=Path,default=Path('data/feature_study'))
    args=p.parse_args();dataset_bytes=args.games.read_bytes();dataset=json.loads(dataset_bytes)
    today=datetime.now(ET).date().isoformat()
    if dataset.get('pagination_complete') is not True:raise ValueError('Complete independent dataset required')
    games=[g for g in validate_games(dataset['games']) if g['status']=='final' and g['date']<today]
    result=assess(feature_stream(games))
    result['provenance']=dict(input_sha256=hashlib.sha256(dataset_bytes).hexdigest(),
                              code_sha256={name:hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in
                                           ('nba_feature_study.py','nba_forecast.py','nba_games.py','nba_calibration.py','nba_elo_baseline.py')},
                              generated_at_utc=datetime.now(timezone.utc).isoformat(),
                              source=dataset.get('source'),final_games_used=len(games))
    write_json(args.output/'assessment.json',result)
    print(json.dumps({k:result[k] for k in ('train_games','raw_elo','same_window_logistic_control','rest_form_candidate','by_season')},indent=2))


if __name__=='__main__':
    try:main()
    except (ValueError,OSError,KeyError,TypeError) as exc:raise SystemExit('Feature study stopped: '+str(exc))
