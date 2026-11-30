"""Freeze the selected LightGBM and issue time-stamped pregame probabilities with an LR benchmark."""
import argparse
import json
import os
import tempfile
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import lightgbm as lgb
import numpy as np
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from nba_accuracy_study import PARAMETERS, add_history, inputs, load_boxes
from nba_games import ET, parse_time
from nba_study import span
from nba_turnover_view import derive
from nba_walkforward import PROTOCOL, ROOT, inputs_for_fit, pregame
from study_features import build
from study_models import Config, estimator
from study_sources import digest, record, save


def load(path):
    return json.loads(path.read_bytes())


def fit(history, run, out):
    result=load(run/'results.json')
    decision=load(run/'decision-2027.json')
    spec=load(PROTOCOL)
    if result['protocol_sha256']!=digest(PROTOCOL.read_bytes()) or result['future_candidate']!=decision['selected']:
        raise ValueError('Experiment protocol or winner mismatch')
    if decision['selected']!='all_lightgbm':
        raise ValueError('This deployment exports the 2026-27 locked LightGBM experiment')
    for files,folder in ((result['code'],ROOT),(result['manifests'],history)):
        for name,expected in files.items():
            if digest((folder/name).read_bytes())!=expected:
                raise ValueError(f'Frozen input or code changed: {name}')
    rows,_,_,_=inputs_for_fit(history,spec)
    x,_,full=inputs(rows)
    y=[r['result'] for r in rows]
    gb=estimator(Config('lightgbm',depth=spec['lightgbm_depth'])).fit(full,y)
    lr=LogisticRegression(**PARAMETERS['logistic']).fit(x,y)
    save(out/'lightgbm.txt',gb.booster_.model_to_string().encode())
    reload=lgb.Booster(model_file=str(out/'lightgbm.txt'))
    np.testing.assert_array_equal(gb.booster_.predict(full,num_threads=1),reload.predict(full,num_threads=1))
    np.testing.assert_allclose(lr.predict_proba(x)[:,1],expit(x@lr.coef_[0]+lr.intercept_[0]),rtol=1e-12)
    record(out/'lock.json',dict(model=decision['selected'],season=decision['season'],trained=span(rows),
           logistic_coef=lr.coef_[0].tolist(),logistic_intercept=float(lr.intercept_[0]),
           platt_slope=decision['platt_slope'],platt_intercept=decision['platt_intercept'],
           results_sha256=digest((run/'results.json').read_bytes()),decision_sha256=digest((run/'decision-2027.json').read_bytes()),
           lightgbm_sha256=digest((out/'lightgbm.txt').read_bytes()),history=result['manifests'],
           code=result['code']|{script:digest((ROOT/script).read_bytes()) for script in ('nba_expanded_forecast.py','nba_turnover_view.py')},
           frozen_at=datetime.now(timezone.utc).isoformat()))


def joined(history, current, target):
    for sub,meta,key in [('schedule','games.json','assets'),('players','manifest.json','files'),('context','manifest.json','files')]:
        a,b=[load(root/sub/meta) for root in (history,current)]
        if {r['season'] for r in a[key]} & {r['season'] for r in b[key]}:
            raise ValueError('Historical seasons overlap current snapshot')
        merged=dict(b)
        merged[key]=a[key]+b[key]
        if sub=='schedule':
            merged['games']=a['games']+b['games']
            merged['requested_start_season']=a['requested_start_season']
        for root,doc in ((history,a),(current,b)):
            for entry in doc[key]:
                path=Path(sub)/('raw' if sub=='schedule' else '')/entry.get('name',entry.get('file'))
                dest=target/path
                dest.parent.mkdir(parents=True,exist_ok=True)
                os.link(root/path,dest)
        record(target/sub/meta,merged)


def fixtures(games, target_day, now):
    today=now.astimezone(ET).date().isoformat()
    upcoming=[]
    skipped={}
    for g in games:
        if g['date']!=target_day or g['status']!='scheduled':
            continue
        tip=parse_time(g['start_utc'])
        if not now+timedelta(minutes=60)<=tip<=now+timedelta(hours=36):
            skipped[g['game_id']]='outside_issue_window'
            continue
        teams={g['away'],g['home']}
        unresolved=[p['game_id'] for p in games if p['date']<=target_day and p['game_id']!=g['game_id']
                    and parse_time(p['start_utc'])<tip and teams & {p['away'],p['home']}
                    and p['status'] not in ('postponed','canceled')
                    and (p['date']>=today or p['status']!='final')]
        if unresolved:
            skipped[g['game_id']]='intervening_or_unresolved_fixture:'+','.join(sorted(unresolved))
        else:
            upcoming.append(g)
    return upcoming,skipped


def issue(history, current, model, ledger, target_day):
    now=datetime.now(timezone.utc)
    today=now.astimezone(ET).date()
    lock=load(model/'lock.json')
    for files,folder in ((lock['history'],history),(lock['code'],ROOT)):
        for name,expected in files.items():
            if digest((folder/name).read_bytes())!=expected:
                raise ValueError('Frozen dependency changed: '+name)
    if digest((model/'lightgbm.txt').read_bytes())!=lock['lightgbm_sha256'] or parse_time(lock['frozen_at'])>now:
        raise ValueError('Invalid model freeze')
    sch=load(current/'schedule/games.json')
    pp=load(current/'players/manifest.json')
    ctx=load(current/'context/manifest.json')
    team,=[f for f in ctx['files'] if f['table']=='team_boxscores' and f.get('state')=='verified']
    dates=[sch['completed_at_utc'],pp['fetched_at'],team['fetched_at'],team['updated_at']]
    dates.extend(a['source_updated_at_utc'] for a in sch['assets'])
    dates.extend(a['updated_at'] for a in pp['files'])
    if (not sch['pagination_complete'] or {g['season'] for g in sch['games']}!={lock['season']}
            or any(parse_time(t)>now for t in dates)
            or now-min(parse_time(a['source_updated_at_utc']) for a in sch['assets'])>timedelta(hours=36)):
        raise ValueError('Current-season receipt is stale, incomplete or in the future')
    targets,skips=fixtures(sch['games'],target_day,now)
    ledger.mkdir(parents=True,exist_ok=True)
    lock_hash=digest((model/'lock.json').read_bytes())
    lock_dir=ledger/lock_hash
    lock_dir.mkdir(exist_ok=True)
    placed=[]
    if targets:
        with tempfile.TemporaryDirectory(dir=ledger) as tmp:
            working=Path(tmp)
            derive(current,working/'season')
            view=working/'joined'
            joined(history,working/'season',view)
            cutoff=(today-timedelta(days=1)).isoformat()
            rows=build(view,cutoff,targets)
            games={g['game_id']:g for g in load(view/'schedule/games.json')['games'] if g['status']=='final' and g['date']<=cutoff}
            boxes=load_boxes(view,{g['season'] for g in games.values()},games)
            # Only prior finals have a box. Dummy margins satisfy the frozen history
            # builder's training-label slot; pregame() drops it before inference.
            add_history(rows,games|{g['game_id']:dict(g,home_score=0,away_score=0) for g in targets},boxes)
            selected={r['game_id']:r for r in rows if r['result'] is None}
            x,_,full=inputs(pregame([selected[g['game_id']] for g in targets]))
            p=lgb.Booster(model_file=str(model/'lightgbm.txt')).predict(full,num_threads=1)
            benchmark=expit(x@np.array(lock['logistic_coef'])+lock['logistic_intercept'])
            calibrated=expit(lock['platt_slope']*logit(np.clip(p,1e-8,1-1e-8))+lock['platt_intercept'])
            for g,pr,lr,pc in zip(targets,p,benchmark,calibrated,strict=True):
                stamp=datetime.now(timezone.utc)
                gid=g['game_id']
                if stamp+timedelta(minutes=60)>parse_time(g['start_utc']) or stamp.astimezone(ET).date()!=today:
                    skips[gid]='issue_cutoff_elapsed'
                    continue
                item=dict(game_id=gid,date=g['date'],home=g['home'],away=g['away'],start_utc=g['start_utc'],
                          issued_at=stamp.isoformat(),history_through=cutoff,lock_sha256=lock_hash,
                          lightgbm=float(pr),logistic=float(lr),lightgbm_platt=float(pc),
                          sources={path:digest((current/path).read_bytes()) for path in ('schedule/games.json','context/manifest.json','players/manifest.json')})
                try:
                    record(lock_dir/(gid+'.json'),item)
                    placed.append(gid)
                except FileExistsError:
                    skips[gid]='already_issued'
    stamp=datetime.now(timezone.utc)
    record(lock_dir/('run-'+stamp.strftime('%Y%m%dT%H%M%S%fZ')+'.json'),
           dict(date=target_day,issued=placed,skip=skips,completed_at=stamp.isoformat()))
    print(f'issued={len(placed)} skipped={len(skips)}',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    cmd=p.add_subparsers(dest='action',required=True)
    f=cmd.add_parser('fit')
    for key in ('history','run','out'):
        f.add_argument(key,type=Path)
    i=cmd.add_parser('issue')
    for key in ('history','current','model','ledger'):
        i.add_argument(key,type=Path)
    i.add_argument('--day',required=True,type=date.fromisoformat)
    a=p.parse_args()
    with threadpool_limits(limits=1):
        if a.action=='fit':
            a.out.mkdir(parents=True,exist_ok=False)
            fit(a.history,a.run,a.out)
        else:
            issue(a.history,a.current,a.model,a.ledger,a.day.isoformat())
