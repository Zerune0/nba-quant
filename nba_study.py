"""Reproduce NBA model development, frozen temporal testing and timestamped scoreboard inference."""
import argparse
import csv
import gzip
import io
import json
import platform
import sys
from collections import Counter
from dataclasses import asdict
from datetime import date, timedelta
from importlib import metadata
from pathlib import Path

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from nba_games import ET, parse_time
from nba_identity import team_code
from study_features import build
from study_models import (calibrated, calibrator, candidates, date_intervals, live_x, metrics, predict,
                          train, train_live)
from study_sources import digest, record, save

ROOT = Path(__file__).resolve().parent
PROTOCOL = ROOT/'experiments/2026-11-27/protocol.json'
CODE = ['nba_study.py','study_sources.py','study_features.py','study_models.py','sdv_data.py','nba_forecast.py',
        'nba_calibration.py','nba_elo_baseline.py','nba_games.py','nba_identity.py']


def fingerprint(path):
    return digest(path.read_bytes())


def signature(root):
    return dict(protocol=fingerprint(PROTOCOL), code={p:fingerprint(ROOT/p) for p in CODE},
                inputs={p:fingerprint(root/p) for p in ('schedule/games.json','players/manifest.json')},
                python=platform.python_version(), packages={line.split('==')[0]:metadata.version(line.split('==')[0])
                for line in (ROOT/'requirements-study.txt').read_text().splitlines() if line})


def span(rows):
    return dict(n=len(rows),first=min(r['date'] for r in rows),last=max(r['date'] for r in rows))


def targets(rows):
    return [r['result'] for r in rows]


def write_table(path, rows):
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer,fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    save(path,gzip.compress(buffer.getvalue().encode(),mtime=0))


def development(root, out):
    protocol = json.loads(PROTOCOL.read_bytes())
    cut = date.fromisoformat(protocol['calibration_end_exclusive']) - timedelta(days=1)
    rows = build(root,cut.isoformat())
    fit = [r for r in rows if r['date']<protocol['selection_training_end']]
    cal = [r for r in rows if r['date']>=protocol['calibration_start']]
    if max(r['date'] for r in fit)>=min(r['date'] for r in cal):
        raise ValueError('Overlapping training and calibration')
    grid = candidates()
    results = {cfg.name():dict(config=asdict(cfg),folds=[]) for cfg in grid}
    rolling = []
    live_results = []
    for season in protocol['rolling_validation_end_years']:
        prior = [r for r in fit if r['season']<season]
        val = [r for r in fit if r['season']==season]
        if span(prior)['last']>=span(val)['first']:
            raise ValueError('Temporal fold overlap')
        for cfg in grid:
            p = predict(val,cfg,train(prior,cfg))
            score = metrics(targets(val),p)
            results[cfg.name()]['folds'].append(dict(train=span(prior),validate=span(val),metrics=score))
            rolling.extend(dict(game_id=r['game_id'],date=r['date'],result=r['result'],model=cfg.name(),prob=float(v))
                           for r,v in zip(val,p))
        for q in (1,2,3):
            valid = [r for r in val if r['quarter_margins']]
            model = train_live(prior,q)
            live_results.append(dict(season=season,quarter=q,train=span([r for r in prior if r['quarter_margins']]),
                                     validate=span(valid),metrics=metrics(targets(valid),model.predict_proba(live_x(valid,q))[:,1])))
        print(f'滚动验证结束年份 {season}，共 {len(val)} 场',flush=True)
    for trial in results.values():
        folds = trial['folds']
        trial['rolling_log_loss'] = sum(f['metrics']['log_loss']*f['metrics']['n'] for f in folds)/sum(f['metrics']['n'] for f in folds)
    ranked = sorted(grid,key=lambda cfg:(results[cfg.name()]['rolling_log_loss'],cfg.name()))
    by_family = {}
    for cfg in ranked:
        by_family.setdefault(cfg.family,cfg)
    winner = ranked[0]
    models = {family:(cfg,train(fit,cfg)) for family,cfg in by_family.items()}
    pcal = predict(cal,*models[winner.family])
    scale = calibrator(pcal,targets(cal))
    valid_cal = [r for r in cal if r['quarter_margins']]
    live = {}
    for q in (1,2,3):
        fitted = train_live(fit,q)
        scale_q = calibrator(fitted.predict_proba(live_x(valid_cal,q))[:,1],targets(valid_cal))
        live[q] = (fitted,scale_q)
    package = dict(models=models,winner=winner.family,scale=scale,live=live)
    with (out/'models.joblib').open('xb') as handle:
        joblib.dump(package,handle,compress=3)
    write_table(out/'rolling.csv.gz',rolling)
    record(out/'trials.json',results)
    record(out/'live_rolling.json',live_results)
    lock = dict(signature=signature(root),winner=asdict(winner),family_finalists={k:asdict(c) for k,c in by_family.items()},
                estimator_parameters={k:m.get_params() for k,(c,m) in models.items() if hasattr(m,'get_params') and k!='xgboost'},
                training=span(fit),calibration=span(cal),live_calibration=span(valid_cal),
                calibration_coefficients=dict(slope=scale.coef_.tolist(),intercept=scale.intercept_.tolist()),
                models_sha256=fingerprint(out/'models.joblib'),trials_sha256=fingerprint(out/'trials.json'),
                study_command='nba_study.py develop',failure=None)
    record(out/'lock.json',lock)


def load_frozen(root, frozen, same_data=True):
    lock = json.loads((frozen/'lock.json').read_bytes())
    current = signature(root)
    for key in ('protocol','code','packages','python') + (('inputs',) if same_data else ()):
        if current[key] != lock['signature'][key]:
            raise ValueError('Frozen run signature differs: '+key)
    if fingerprint(frozen/'models.joblib') != lock['models_sha256'] or fingerprint(frozen/'trials.json') != lock['trials_sha256']:
        raise ValueError('Frozen artifacts differ')
    # Only load the project's own trusted local development artifacts.
    return joblib.load(frozen/'models.joblib')


def evaluation(root,out,frozen):
    package = load_frozen(root,frozen)
    spec = json.loads(PROTOCOL.read_bytes())
    built = build(root,spec['holdout_end_inclusive'])
    hold = [r for r in built if r['date']>=spec['holdout_start']]
    probabilities = {f:predict(hold,*pair) for f,pair in package['models'].items()}
    probabilities['selected_platt'] = calibrated(package['scale'],probabilities[package['winner']])
    predictions = [dict(game_id=r['game_id'],date=r['date'],home=r['home'],away=r['away'],result=r['result'],
                        **{k:float(p[i]) for k,p in probabilities.items()}) for i,r in enumerate(hold)]
    scores = {k:metrics(targets(hold),p) for k,p in probabilities.items()}
    valid = [r for r in hold if r['quarter_margins']]
    live_scores = {}
    live_predictions = []
    for q,(model,scale) in package['live'].items():
        p = calibrated(scale,model.predict_proba(live_x(valid,q))[:,1])
        live_scores[q] = metrics(targets(valid),p)
        live_predictions.extend(dict(game_id=r['game_id'],date=r['date'],result=r['result'],quarter=q,
                                     margin=r['quarter_margins'][q-1],prob=float(v)) for r,v in zip(valid,p))
    write_table(out/'pregame.csv.gz',predictions)
    write_table(out/'in_game.csv.gz',live_predictions)
    record(out/'scores.json',dict(lock_sha256=fingerprint(frozen/'lock.json'),holdout=span(hold),candidate=package['winner'],
           pregame=scores,live=live_scores,live_matched_pregame=metrics(targets(valid),[r['elo'] for r in valid]),
           interval=date_intervals(hold,probabilities['selected_platt']),stable_by_date={
           d:metrics([r['result'] for r in predictions if r['date']==d],
                     [r['selected_platt'] for r in predictions if r['date']==d]) for d in sorted({r['date'] for r in hold})},
           coverage={s:dict(games=len(group),with_periods=sum(bool(r['quarter_margins']) for r in group),
                            projected_rosters=sum(r['roster3'] for r in group))
                     for s in sorted({r['season'] for r in built}) if (group:=[r for r in built if r['season']==s])},
           orders_submitted=0))


def score_snapshot(root,out,frozen,snapshot):
    package = load_frozen(root,frozen,same_data=False)
    receipt = json.loads((snapshot/'receipt.json').read_bytes())
    from study_features import verified_bytes
    observed = parse_time(receipt['scoreboard']['received_at'])
    source = json.loads(verified_bytes(snapshot/'scoreboard.json',receipt['scoreboard']['sha256']))
    dataset = json.loads((root/'schedule/games.json').read_bytes())
    if parse_time(dataset['completed_at_utc'])>observed or parse_time(json.loads((root/'players/manifest.json').read_bytes())['fetched_at'])>observed:
        raise ValueError('Historical inputs acquired after scoreboard observation')
    games = {g['game_id']:g for g in dataset['games']}
    board, matches, skips = {},[],[]
    day = observed.astimezone(ET).date()
    for event in source['events']:
        gid = event['id']
        g = games.get(gid)
        c = event['competitions'][0]
        teams = {t['homeAway']:t for t in c['competitors']}
        if not g or g['date']!=day.isoformat() or any(team_code(teams[s]['team']['abbreviation'])!=g[s] for s in ('home','away')) or parse_time(event['date'])!=parse_time(g['start_utc']):
            skips.append(dict(id=gid,reason='schedule_mismatch'))
            continue
        status = event['status']
        state = status['type']['state']
        completed_q = int(status['period']) - int(status['type']['name']!='STATUS_END_PERIOD')
        if state=='pre' and parse_time(g['start_utc'])>observed:
            q,margin = 0,None
        elif state=='in' and 1<=completed_q<=3 and parse_time(g['start_utc'])<=observed:
            q = completed_q
            scores = {s:{int(x['period']):x['value'] for x in teams[s].get('linescores',[])} for s in ('home','away')}
            if not all(all(i in scores[s] for i in range(1,q+1)) for s in scores):
                skips.append(dict(id=gid,reason='missing_completed_period'))
                continue
            margin = sum(scores['home'][i]-scores['away'][i] for i in range(1,q+1))
        else:
            skips.append(dict(id=gid,reason='no_supported_checkpoint'))
            continue
        matches.append(dict(g,status='forecast',home_score=None,away_score=None))
        board[gid]=(q,margin)
    rows = build(root,(day-timedelta(days=1)).isoformat(),matches)
    forecasts = []
    for r in rows:
        if r['game_id'] not in board:
            continue
        q,margin = board[r['game_id']]
        if q:
            model,scale = package['live'][q]
            p = calibrated(scale,model.predict_proba([[r['elo_logit'],margin/10]])[:,1])[0]
        else:
            p = calibrated(package['scale'],predict([r],*package['models'][package['winner']]))[0]
        forecasts.append(dict(game_id=r['game_id'],home=r['home'],away=r['away'],quarter_completed=q,
                              start_utc=r['start_utc'],margin_at_checkpoint=margin,home_probability=float(p)))
    record(out/'snapshot_predictions.json',dict(observed_at=observed.isoformat(),mode='archived_snapshot_replay',
           model_lock_sha256=fingerprint(frozen/'lock.json'),source_sha256=receipt['scoreboard']['sha256'],
           forecasts=forecasts,skipped=skips,orders_submitted=0))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['develop','evaluate','snapshot'])
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--frozen',type=Path)
    parser.add_argument('--snapshot',type=Path)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    try:
        with threadpool_limits(limits=1):
            if args.mode=='develop':
                development(args.data,args.out)
            elif args.mode=='evaluate':
                evaluation(args.data,args.out,args.frozen)
            else:
                score_snapshot(args.data,args.out,args.frozen,args.snapshot)
    except Exception as exc:
        record(args.out/'failure.json',dict(command=sys.argv[1:],error=str(exc),kind=type(exc).__name__))
        raise
