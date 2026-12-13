"""Freeze and apply strong baseline and two player variants at live period breaks."""
import argparse
import io
import json
import shutil
from collections import defaultdict, deque
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from nba_games import parse_time
from nba_three_layer import accumulate, box_rows
from nba_three_layer_depth import VARIANTS, build, information, matrix, player_inputs
from study_sources import digest, record

METHODS=('baseline','rotation_recent','current_lineup')
TARGETS=('game','next_period')


def freeze(schedule, context, players, pregame, previous, out):
    state={}
    corpus,_,sources=build(schedule,context,players,pregame,state)
    out.mkdir()
    old=json.loads((previous/'lock.json').read_bytes())
    for name,sha in old['files'].items():
        source=previous/name
        if digest(source.read_bytes())!=sha:
            raise ValueError('Existing GRU bundle changed')
        (out/name).parent.mkdir(exist_ok=True)
        shutil.copyfile(source,out/name)
    for target in TARGETS:
        rows=[row for y in (2023,2024,2025) for row in corpus[y][target,'boundary']]
        counts=defaultdict(int)
        for row in rows:
            counts[row[0]]+=1
        weight=[1/counts[r[0]] for r in rows]
        fits={}
        for method in METHODS:
            fit=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=500))
            fits[method]=fit.fit(matrix(rows,VARIANTS[method]),[r[3] for r in rows],
                                 logisticregression__sample_weight=weight)
        joblib.dump(fits,out/target/'depth.joblib')
    record(out/'history.json',dict(totals={str(k):v.tolist() for k,v in state['totals'].items()},
        banks={y:{str(k):v.tolist() for k,v in b.items()} for y,b in state['banks'].items()},
        standings=[[team,q,v.tolist()] for (team,q),v in state['standings'].items()]))
    files={str(p.relative_to(out)):digest(p.read_bytes()) for p in out.rglob('*') if p.is_file()}
    record(out/'lock.json',dict(frozen_at=datetime.now(timezone.utc).isoformat(), training_end_season=2025,
        selection_season=2025,files=files,depth_methods=METHODS,previous_lock_sha256=digest((previous/'lock.json').read_bytes()),
        historical_inputs=sources,schedule_sha256=digest(schedule.read_bytes())))


def context_for_game(root, current, pregame):
    issue=json.loads(pregame.read_bytes())
    now=datetime.now(timezone.utc)
    if not parse_time(issue['issued_at'])<=now<parse_time(issue['start_utc']):
        raise ValueError('Cannot construct player context after tip')
    lock_path=root/'lock.json'
    lock_bytes=lock_path.read_bytes()
    manifest=json.loads(lock_bytes)
    paths={k:current/k for k in ('schedule/games.json','players/manifest.json')}
    for key,p in paths.items():
        if digest(p.read_bytes())!=issue['sources'][key]:
            raise ValueError('Current source differs from issued input')
    history=(root/'history.json').read_bytes()
    if digest(history)!=manifest['files']['history.json']:
        raise ValueError('Historical context hash mismatch')
    initial=json.loads(history)
    schedule=json.loads(paths['schedule/games.json'].read_bytes())
    players=json.loads(paths['players/manifest.json'].read_bytes())
    box,=players['files']
    bp=current/'players'/box['name']
    if digest(bp.read_bytes())!=box['sha256']:
        raise ValueError('Current box archive hash mismatch')
    if issue['history_through']>=issue['date'] or any(
            parse_time(value)>parse_time(issue['issued_at']) for value in
            (schedule['completed_at_utc'],players['fetched_at'],box['updated_at'])):
        raise ValueError('Sources were not available at issuance')
    current_season=defaultdict(lambda:np.zeros(3))
    totals=defaultdict(lambda:np.zeros(3),{k:np.array(v) for k,v in initial['totals'].items()})
    rotations=defaultdict(lambda:deque(maxlen=5))
    boxes=box_rows(bp)
    for game in sorted(schedule['games'],key=lambda g:(g['date'],g['game_id'])):
        if game['status']!='final' or game['date']>issue['history_through']:
            continue
        lines=defaultdict(dict)
        for pid,team,mins,margin,points in boxes.get(game['game_id'],()):
            line=(str(pid),team,mins,margin,points)
            accumulate(totals,line)
            accumulate(current_season,line)
            lines[team][str(pid)]=mins
        for team in (game['home'],game['away']):
            rotations[team].append(lines[team])
    recent=defaultdict(lambda:np.zeros(3),current_season)
    for year,bank in initial['banks'].items():
        for pid,values in bank.items():
            recent[pid]=recent[pid]+np.array(values)*.5**(2027-int(year))
    sides=(issue['home'],issue['away'])
    return dict(sides=sides,totals={p:x.tolist() for p,x in totals.items()},
                recent={p:x.tolist() for p,x in recent.items()},
                rotations={t:list(rotations[t]) for t in sides},
                standings=[[t,q,x] for t,q,x in initial['standings'] if t in sides],
                lock_sha256=digest(lock_bytes),**({'blend':True} if 'blend' in manifest else {}))


@lru_cache(maxsize=4)
def depth_models(root, lock_hash, target):
    raw=(root/'lock.json').read_bytes()
    if digest(raw)!=lock_hash:
        raise ValueError('Depth model lock changed')
    key=f'{target}/depth.joblib'
    payload=(root/key).read_bytes()
    if digest(payload)!=json.loads(raw)['files'][key]:
        raise ValueError('Depth model bytes changed')
    return joblib.load(io.BytesIO(payload))


def feature_blocks(state,prior,context,target):
    standings={(team,q):np.array(v) for team,q,v in context['standings']}
    q=state['period']
    history=[standings.get((team,q+1),np.zeros(3)) for team in context['sides']]
    blocks=information(state,prior,history,target)
    blocks.update(player_inputs(state,context['sides'],context['rotations'],defaultdict(float),
        context['totals'],context['recent'],{},target=='next_period'))
    return blocks


def predictions(root,lock_hash,state,prior,context):
    if context['lock_sha256']!=lock_hash:
        raise ValueError('Wrong depth feature context')
    result={}
    for target in TARGETS:
        blocks=feature_blocks(state,prior,context,target)
        result[target]={method:model.predict_proba(matrix([(None,None,None,None,blocks)],VARIANTS[method]))[0].tolist()
                        for method,model in depth_models(root,lock_hash,target).items()}
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('schedule','context','players','pregame','previous','out'):
        parser.add_argument(key,type=Path)
    args=parser.parse_args()
    with threadpool_limits(limits=2):
        freeze(args.schedule,args.context,args.players,args.pregame,args.previous,args.out)
