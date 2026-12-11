"""Compare pregame availability and projected-minute features on the same historical games."""
import argparse
import csv
import gzip
import json
import math
import unicodedata
from collections import Counter, defaultdict, deque
from itertools import groupby
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

from nba_games import parse_time
from nba_identity import team_code
from nba_injury_index import decision_eligible
from nba_event_comparison import paired_interval
from nba_walkforward_verify import scores
from study_sources import digest, record

SPEC=Path(__file__).resolve().parent/'experiments/pregame-injury-expansion/protocol.json'


def load(p):
    return json.loads(p.read_bytes())


def name_key(name):
    if ',' in name:
        family,given=name.split(',',1)
        name=given+' '+family
    return ''.join(c for c in unicodedata.normalize('NFKD',name.casefold()) if c.isalnum())


def prior_minutes(history):
    if any(not game for _,game in history):
        return None
    lookup=defaultdict(set)
    totals=Counter()
    for _,rotation in history:
        for pid,(key,minutes) in rotation.items():
            lookup[key].add(pid)
            totals[pid]+=minutes
    return {key:totals[next(iter(ids))]/len(history) for key,ids in lookup.items() if len(ids)==1}


def team_boxes(root,season):
    import pyarrow.parquet as pq
    meta,=[v for v in load(root/'players/manifest.json')['files'] if v['season']==season]
    path=root/'players'/meta['name']
    if digest(path.read_bytes())!=meta['sha256']:
        raise ValueError('Player data checksum mismatch')
    roster=defaultdict(dict)
    cols=['game_id','team_abbreviation','athlete_id','athlete_display_name','minutes']
    for r in pq.read_table(path,columns=cols).to_pylist():
        if r['athlete_id'] is None or not r['athlete_display_name']:
            if r['minutes']:
                raise ValueError('Unidentified rotation minutes')
            continue
        m=r['minutes'] or 0.
        if not math.isfinite(m) or not 0<=m<=80:
            raise ValueError('Invalid rotation minutes')
        key=(str(r['game_id']),team_code(r['team_abbreviation']))
        row=(name_key(r['athlete_display_name']),m)
        pid=r['athlete_id']
        if pid in roster[key] and roster[key][pid]!=row:
            raise ValueError('Conflicting player box rows')
        roster[key][pid]=row
    complete={}
    for key,lineup in roster.items():
        total=sum(v[1] for v in lineup.values())
        expected=240+25*max(0,round((total-240)/25))
        if sum(v[1]>0 for v in lineup.values())>=5 and abs(total-expected)<=12:
            complete[key]=lineup
    return complete,meta['sha256']


def latest_reports(rows, games):
    by_report=defaultdict(dict)
    for r in rows:
        gid=r['game_id']
        if gid not in games:
            continue
        game=games[gid]
        team=r['team']
        stamp=parse_time(r['published_at'])
        if (r['date'],r['home'],r['away'])!=(game['date'],game['home'],game['away']) or team not in (game['home'],game['away']):
            raise ValueError('Report matchup mismatch')
        if not decision_eligible(stamp,parse_time(game['start_utc'])):
            continue
        if not r['pregame_eligible'] or r['tipoff']!=game['start_utc']:
            raise ValueError('Report decision cutoff mismatch')
        key=(gid,stamp)
        entries=by_report[key].setdefault(team,{})
        name=name_key(r['player']) if r['player'] else ''
        if name in entries or (not name and r['status']!='NOT_YET_SUBMITTED'):
            raise ValueError('Missing or duplicate report name')
        entries[name]=r['status']
    latest={}
    for (gid,ts),teams in sorted(by_report.items()):
        latest[gid]=(ts,teams)
    return latest


def exposure(statuses,minutes,weights):
    value=lost_minutes=0.
    matched=unmatched=0
    for name,status in statuses.items():
        w=weights[status]
        value+=w
        if w>0:
            if name in minutes:
                matched+=1
                lost_minutes+=w*minutes[name]
            else:
                unmatched+=1
    return value,lost_minutes,matched,unmatched


def matrix(rows,key):
    return np.array([[1.,r[key]] if key else [1.] for r in rows],dtype=float)


def fit_model(train,key,l2):
    x=matrix(train,key)
    base=logit([r['base'] for r in train])
    y=np.array([r['result'] for r in train])
    def objective(beta):
        z=base+x@beta
        return np.sum(np.logaddexp(0,z)-y*z)+l2*(beta@beta)/2, x.T@(expit(z)-y)+l2*beta
    solved=minimize(objective,np.zeros(x.shape[1]),jac=True,method='BFGS')
    if not solved.success:
        raise ValueError(str(solved.message))
    return solved.x.tolist()


def prepare(root, reports, prediction_path, spec):
    games={g['game_id']:g for g in load(root/'schedule/games.json')['games']
           if g['status']=='final' and g['season']==spec['season_end_year'] and g['date']<=spec['evaluation'][1]}
    idx=latest_reports(reports,games)
    boxes,box_hash=team_boxes(root,spec['season_end_year'])
    with gzip.open(prediction_path,'rt') as f:
        probabilities={r['game_id']:float(r['all_reference']) for r in csv.DictReader(f)}
    lengths=spec['previous_team_games']
    hist=defaultdict(lambda:deque(maxlen=max(lengths)))
    output=[]
    reason=Counter()
    for day, batch in groupby(sorted(games.values(),key=lambda r:(r['date'],r['game_id'])),key=lambda g:g['date']):
        batch=list(batch)
        for g in batch:
            if day<spec['training'][0]:
                continue
            gid=g['game_id']
            teams=(g['home'],g['away'])
            if gid not in idx:
                reason['missing_timely_report']+=1
                continue
            stamp,report=idx[gid]
            if any(not report.get(t) or 'NOT_YET_SUBMITTED' in report[t].values() for t in teams):
                reason['missing_team_submission']+=1
                continue
            previous=[list(hist[t]) for t in teams]
            if any(len(v)<max(lengths) or prior_minutes(v) is None for v in previous):
                reason['insufficient_prior_boxscores']+=1
                continue
            row=dict(game_id=gid,date=day,published_at=stamp.isoformat(),tipoff=g['start_utc'],
                     base=probabilities[gid],result=int(g['home_score']>g['away_score']),
                     prior_games=[[key for key,_ in logs] for logs in previous])
            for k in lengths:
                h,a=[exposure(report[t],prior_minutes(logs[-k:]),spec['availability_weights'])
                     for t,logs in zip(teams,previous,strict=True)]
                row.update(count_delta=h[0]-a[0])
                row[f'minutes_{k}']=(h[1]-a[1])/24
                row[f'matched_{k}']=h[2]+a[2]
                row[f'unmatched_{k}']=h[3]+a[3]
            output.append(row)
            reason['included']+=1
        for g in batch:
            for t in (g['home'],g['away']):
                hist[t].append((g['game_id'],boxes.get((g['game_id'],t))))
    return output,reason,box_hash


def predict(rows,key,coef):
    return expit(logit([r['base'] for r in rows])+matrix(rows,key)@np.asarray(coef))


def experiment(args):
    spec=load(SPEC)
    rows=[]
    report_sources={}
    for path in args.reports:
        doc=load(path)
        rows.extend(doc['rows'] if isinstance(doc,dict) else doc)
        report_sources[path.name]=digest(path.read_bytes())
    data,coverage,box_hash=prepare(args.root,rows,args.predictions,spec)
    phases={k:[r for r in data if spec[k][0]<=r['date']<=spec[k][1]]
            for k in ('training','selection','evaluation')}
    train,val,test=(phases[key] for key in phases)
    keys=['intercept','count_delta',*[f'minutes_{n}' for n in spec['previous_team_games']]]
    for name,key in [(k,None if k=='intercept' else k) for k in keys]:
        p=predict(val,key,fit_model(train,key,5.))
        for r,prob in zip(val,p,strict=True):
            r[name]=float(prob)
    validation={k:scores(val,k) for k in keys}
    winner=min(keys[2:],key=lambda k:validation[k]['log_loss'])
    record(args.out/'selection.json',dict(selected=winner,validation=validation))
    coefficients={}
    for k in ('intercept','count_delta',winner):
        key=None if k=='intercept' else k
        coefficients[k]=fit_model(train+val,key,5.)
    record(args.out/'lock.json',dict(selected=winner,coefficients=coefficients,fit_n=len(train)+len(val)))
    for k,beta in coefficients.items():
        p=predict(test,None if k=='intercept' else k,beta)
        for r,prob in zip(test,p,strict=True):
            r[k]=float(prob)
    ids=np.array([r['game_id'] for r in test])
    y=np.array([r['result'] for r in test])
    def probs(k):
        p=np.array([r[k] for r in test])
        return np.column_stack((1-p,p))
    record(args.out/'results.json',dict(protocol_sha256=digest(SPEC.read_bytes()),coverage=coverage,
        partitions={k:len(v) for k,v in phases.items()},report_sources=report_sources,
        player_box_sha256=box_hash,baseline_sha256=digest(args.predictions.read_bytes()),
        code_sha256=digest(Path(__file__).read_bytes()),
        metrics={k:scores(test,k) for k in ('base',*coefficients)},
        paired=paired_interval(y,ids,probs(winner),probs('intercept')),
        matched_status_rows=sum(r['matched_'+winner.split('_')[-1]] for r in test),
        unmatched_status_rows=sum(r['unmatched_'+winner.split('_')[-1]] for r in test),
        rows=test))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','predictions','out'):
        p.add_argument(k,type=Path)
    p.add_argument('reports',type=Path,nargs='+')
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    try:
        experiment(a)
    except Exception as exc:
        record(a.out/'failure.json',dict(kind=type(exc).__name__,error=str(exc)))
        raise
