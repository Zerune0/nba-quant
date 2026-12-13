"""Apply the frozen advanced models at an observed end-of-period checkpoint."""
import io
import json
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
from lightgbm import Booster

from nba_advanced_period_models import LIVE_METHODS, event_vector, tabular
from nba_games import parse_time
from study_sources import digest


@lru_cache(maxsize=2)
def load_models(root, expected_hash):
    import torch

    raw = (root/'lock.json').read_bytes()
    if digest(raw) != expected_hash:
        raise ValueError('Advanced model lock changed')
    lock = json.loads(raw)
    files = {}
    for name, sha in lock['files'].items():
        content = (root/name).read_bytes()
        if digest(content) != sha:
            raise ValueError('Advanced model artifact changed: '+name)
        files[name] = content
    torch.set_num_threads(1)
    return (
        joblib.load(io.BytesIO(files['game/logistic.joblib'])),
        Booster(model_str=files['game/lightgbm.txt'].decode()),
        joblib.load(io.BytesIO(files['game/forest.joblib'])),
        joblib.load(io.BytesIO(files['next_period/logistic.joblib'])),
        joblib.load(io.BytesIO(files['next_period/gru-scaler.joblib'])),
        torch.jit.load(io.BytesIO(files['next_period/gru.pt']), map_location='cpu').eval(),
    )


def predict_boundary(root, lock_hash, team_period, variants, events):
    import torch

    lr_game, lightgbm, forest, lr_period, scaler, gru = load_models(Path(root), lock_hash)
    sequence = event_vector(events)[None, :, :]
    game = np.asarray([team_period + variants['boundary-game']['projected']])
    period = np.asarray([team_period + variants['boundary-next_period']['projected']])
    if (variants['boundary-game']['decay'], variants['boundary-next_period']['decay']) != (.25,.5):
        raise ValueError('Player decay differs from the frozen advanced specification')
    game_input, period_input = tabular(game,sequence), tabular(period,sequence)
    home = float(lightgbm.predict(game_input,num_threads=1)[0])
    with torch.inference_mode():
        transformed = torch.tensor(scaler.transform(period),dtype=torch.float32)
        probs = gru(transformed,torch.as_tensor(sequence)).softmax(dim=1)[0].tolist()
    forecasts = {
        'game': dict(logistic=lr_game.predict_proba(game_input)[0].tolist(),
                     lightgbm=[1-home,home],forest=forest.predict_proba(game_input)[0].tolist()),
        'next_period': dict(logistic=lr_period.predict_proba(period_input)[0].tolist(),gru=probs),
    }
    for target, methods in LIVE_METHODS.items():
        for m in methods:
            p = np.asarray(forecasts[target][m])
            if not np.isfinite(p).all() or (p<0).any() or abs(p.sum()-1)>1e-6:
                raise ValueError('Invalid live probabilities: '+m)
    return forecasts


def verified_lock(root, expected_hash, tip):
    raw = (root/'lock.json').read_bytes()
    lock = json.loads(raw)
    if (digest(raw) != expected_hash or parse_time(lock['frozen_at']) >= tip
            or lock['training_end_season'] != 2025 or lock['selection_season'] != 2025):
        raise ValueError('Advanced lock was not frozen before tip with the historical split')
    return lock


def enroll(root, pregame):
    from datetime import datetime, timezone
    from study_sources import record

    raw = pregame.read_bytes()
    issue = json.loads(raw)
    tip = parse_time(issue['start_utc'])
    now = datetime.now(timezone.utc)
    context_raw = pregame.with_name('three-layer-context.json').read_bytes()
    context = json.loads(context_raw)
    lock_hash = digest((root/'lock.json').read_bytes())
    lock = verified_lock(root,lock_hash,tip)
    if (not parse_time(lock['frozen_at'])<=now<tip or not parse_time(issue['issued_at'])<=now
            or context['pregame_sha256']!=digest(raw) or context['game_id']!=issue['game_id']
            or not context['player_variants']):
        raise ValueError('Advanced fixture requires valid pre-tip context')
    if lock.get('depth_methods'):
        from nba_depth_live import TARGETS, depth_models
        if context.get('depth',{}).get('lock_sha256')!=lock_hash:
            raise ValueError('Depth context must be frozen before enrollment')
        for target in TARGETS:
            depth_models(root,lock_hash,target)
        if lock.get('blend'):
            from nba_blend_live import load
            if not context['depth'].get('blend'):
                raise ValueError('Blend fixture context is missing')
            load(root,lock_hash)
    load_models(root,lock_hash)
    record(pregame.with_name('advanced-enrollment.json'),dict(game_id=issue['game_id'],
        enrolled_at=now.isoformat(),lock_sha256=lock_hash,pregame_sha256=digest(raw),
        context_sha256=digest(context_raw)))


def paired_rows(rows, final, gid):
    from nba_games import parse_time

    paired = {}
    periods = final['period_finals']
    for row in rows:
        layers = row.get('layers',{})
        if 'advanced' not in layers:
            continue
        quarter = row['period']
        if (layers.get('next_period') != quarter+1 or row['seconds_left']
                or not row['prospective'] or not parse_time(final['start'])<=parse_time(row['received_at'])<parse_time(final['received_at'])):
            raise ValueError('Advanced forecast outside the eligible live checkpoint')
        if quarter in paired:
            continue
        h,a = periods[str(quarter+1)]
        home,away = final['final_score']
        paired[quarter] = dict(game_id=gid,period=quarter,received_at=row['received_at'],
            event_sha256=row['event_sha256'],prediction=layers['advanced'],
            labels={'game':int(home>away),'next_period':int(h>a)+int(h>=a)})
        if 'baseline' in layers['advanced']['game']:
            paired[quarter]['lineup']=layers['lineup']
    return list(paired.values())


def aggregate(settlements):
    from nba_event_models import score

    seen = set()
    locks = set()
    rows = []
    for file in settlements:
        document = json.loads(file.read_bytes())
        gid = document['game_id']
        if gid in seen or 'advanced_boundary_rows' not in document:
            raise ValueError('Duplicate game or missing advanced settlement')
        seen.add(gid)
        locks.add(document['advanced_lock_sha256'])
        rows.extend(document['advanced_boundary_rows'])
    if len(locks)!=1:
        raise ValueError('Settlements use different advanced model locks')
    metrics = {}
    for target, methods in LIVE_METHODS.items():
        if rows:
            expected=set(rows[0]['prediction'][target])
            if 'margin_gru_90_10' in expected:
                from nba_blend_live import METHODS
                methods=METHODS
            elif 'baseline' in expected:
                from nba_depth_live import METHODS
                methods=(*METHODS,'gru') if target=='next_period' else METHODS
            else:
                methods=(*methods,'original_logistic')
            if any(set(r['prediction'][target])!=set(methods) for r in rows):
                raise ValueError('Forecast methods differ on the common cohort')
            metrics[target] = {
                m:score(np.asarray([r['labels'][target] for r in rows]),
                        np.asarray([r['prediction'][target][m] for r in rows]),
                        np.asarray([r['game_id'] for r in rows]))
                for m in methods
            }
    strata={}
    for state in ('confirmed','unknown'):
        cohort=[r for r in rows if r.get('lineup')==state]
        if not cohort:
            continue
        ids=np.asarray([r['game_id'] for r in cohort])
        strata[state]={target:{
            method:score(np.asarray([r['labels'][target] for r in cohort]),
                np.asarray([r['prediction'][target][method] for r in cohort]),ids)
            for method in models} for target,models in metrics.items()}
    return dict(lock_sha256=locks.pop(),enrolled_games=len(seen),scored_games=len({r['game_id'] for r in rows}),
                boundaries=len(rows),metrics=metrics,lineup_strata=strata)


if __name__=='__main__':
    import argparse
    from study_sources import record

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command',required=True)
    enrollment = commands.add_parser('enroll')
    enrollment.add_argument('lock',type=Path)
    enrollment.add_argument('pregame',type=Path)
    summary = commands.add_parser('aggregate')
    summary.add_argument('out',type=Path)
    summary.add_argument('settlements',type=Path,nargs='+')
    args = parser.parse_args()
    if args.command=='enroll':
        enroll(args.lock,args.pregame)
    else:
        record(args.out,aggregate(args.settlements))
