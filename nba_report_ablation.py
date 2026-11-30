"""Test a fixed injury-count adjustment to already out-of-season probabilities on a later fortnight."""
import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

from nba_games import parse_time
from nba_injury_index import decision_eligible
from nba_walkforward_verify import scores
from study_sources import digest, record

SPEC=Path(__file__).resolve().parent/'experiments/2026-11-28-expanded/injury-protocol.json'


def run(snapshot,results,schedule,out):
    spec=json.loads(SPEC.read_bytes())
    teams={}
    for r in json.loads(snapshot.read_bytes()):
        if not decision_eligible(parse_time(r['published_at']),parse_time(r['tipoff'])):
            raise ValueError('Late report in pregame features')
        key=(r['game_id'],r['team'])
        if key in teams:
            raise ValueError('Multiple status snapshots for a team')
        if 'NOT_YET_SUBMITTED' not in r['counts']:
            teams[key]=r
    games={g['game_id']:g for g in json.loads(schedule.read_bytes())['games']}
    with gzip.open(results,'rt') as f:
        estimates=list(csv.DictReader(f))
    rows=[]
    for p in estimates:
        if not spec['fit_from']<=p['date']<=spec['eval_to']:
            continue
        g=games[p['game_id']]
        h,a=(teams.get((g['game_id'],g[side])) for side in ('home','away'))
        if not h or not a:
            continue
        if any(q['tipoff']!=g['start_utc'] for q in (h,a)) or int(p['result'])!=int(g['home_score']>g['away_score']):
            raise ValueError('Schedule or target mismatch')
        hc,ac=h['counts'],a['counts']
        rows.append(dict(game_id=g['game_id'],date=p['date'],result=int(p['result']),p=float(p['selected_raw']),
                    out_delta=hc.get('Out',0)-ac.get('Out',0),
                    uncertain_delta=sum(hc.get(k,0)-ac.get(k,0) for k in ('Doubtful','Questionable'))))
    train=[r for r in rows if r['date']<=spec['fit_to']]
    test=[r for r in rows if r['date']>=spec['eval_from']]
    if max(r['date'] for r in train)>=min(r['date'] for r in test):
        raise ValueError('Training overlaps evaluation')
    fits={}
    for name,columns in [('intercept',()),('injury',('out_delta','uncertain_delta'))]:
        def design(rs):
            return np.array([[1.]+[r[k] for k in columns] for r in rs])
        x=design(train)
        offset=logit([r['p'] for r in train])
        y=np.array([r['result'] for r in train])
        def objective(beta):
            z=offset+x@beta
            reg=spec['l2_penalty']
            return np.sum(np.logaddexp(0,z)-y*z)+reg*(beta@beta)/2, x.T@(expit(z)-y)+reg*beta
        fit=minimize(objective,np.zeros(x.shape[1]),method='BFGS',jac=True)
        if not fit.success:
            raise ValueError(fit.message)
        pred=expit(logit([r['p'] for r in test])+design(test)@fit.x)
        for r,v in zip(test,pred,strict=True):
            r[name]=float(v)
        fits[name]=dict(coefficients=fit.x.tolist(),metrics=scores(test,name))
    record(out,dict(protocol_sha256=digest(SPEC.read_bytes()),inputs={p.name:digest(p.read_bytes()) for p in (snapshot,results,schedule)},
        train_games=len(train),evaluation_games=len(test),fits=fits,rows=test,failure=None,
        date_ranges={group:[min(r['date'] for r in rs),max(r['date'] for r in rs)] for group,rs in [('train',train),('test',test)]}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('snapshot','results','schedule','out'):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    run(a.snapshot,a.results,a.schedule,a.out)
