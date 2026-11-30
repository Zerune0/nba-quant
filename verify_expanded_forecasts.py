"""Replay already issued forecasts without writing or backdating a new forecast."""
import argparse
import json
import tempfile
from datetime import timedelta
from pathlib import Path

import lightgbm as lgb
import numpy as np
from scipy.special import expit, logit

from nba_accuracy_study import add_history, inputs, load_boxes
from nba_expanded_forecast import fixtures, joined
from nba_games import ET, parse_time
from nba_turnover_view import derive
from nba_walkforward import pregame
from study_features import build
from study_sources import digest, record


def verify(history, current, model, ledger, anchor):
    ref=json.loads(anchor.read_bytes())
    lock=json.loads((model/'lock.json').read_bytes())
    if ref['lock_sha256']!=digest((model/'lock.json').read_bytes()) or digest((model/'lightgbm.txt').read_bytes())!=lock['lightgbm_sha256']:
        raise ValueError('Model/anchor mismatch')
    for k,sha in lock['history'].items():
        if digest((history/k).read_bytes())!=sha:
            raise ValueError('Historical model inputs changed')
    source=json.loads((current/'schedule/games.json').read_bytes())
    current_games={g['game_id']:g for g in source['games']}
    rows=[]
    targets=[]
    for gid,sha in ref['game_sha256'].items():
        raw=(ledger/(gid+'.json')).read_bytes()
        r=json.loads(raw)
        issued=parse_time(r['issued_at'])
        if digest(raw)!=sha or r['lock_sha256']!=ref['lock_sha256'] or parse_time(lock['frozen_at'])>issued:
            raise ValueError('Invalid pregame receipt')
        if parse_time(source['completed_at_utc'])>issued or any(digest((current/k).read_bytes())!=v for k,v in r['sources'].items()):
            raise ValueError('Unverified current source')
        expected_cut=(issued.astimezone(ET).date()-timedelta(days=1)).isoformat()
        if expected_cut!=r['history_through']:
            raise ValueError('Cutoff mismatch')
        ok,_=fixtures(source['games'],r['date'],issued)
        if gid not in {g['game_id'] for g in ok}:
            raise ValueError('Candidate ineligible at issuance')
        rows.append(r)
        targets.append(current_games[gid])
    cutoff,={r['history_through'] for r in rows}
    with tempfile.TemporaryDirectory() as tmp:
        work=Path(tmp)
        derive(current,work/'season')
        root=work/'joined'
        joined(history,work/'season',root)
        games={g['game_id']:g for g in json.loads((root/'schedule/games.json').read_bytes())['games'] if g['status']=='final' and g['date']<=cutoff}
        boxes=load_boxes(root,{g['season'] for g in games.values()},games)
        features=build(root,cutoff,targets)
        add_history(features,games|{g['game_id']:dict(g,home_score=0,away_score=0) for g in targets},boxes)
        by_id={r['game_id']:r for r in features if r['result'] is None}
        x,_,full=inputs(pregame([by_id[r['game_id']] for r in rows]))
        p=lgb.Booster(model_file=str(model/'lightgbm.txt')).predict(full,num_threads=1)
        probs=dict(lightgbm=p,logistic=expit(x@np.array(lock['logistic_coef'])+lock['logistic_intercept']),
                   lightgbm_platt=expit(lock['platt_slope']*logit(np.clip(p,1e-8,1-1e-8))+lock['platt_intercept']))
        for k,v in probs.items():
            np.testing.assert_allclose(v,[r[k] for r in rows],rtol=0,atol=1e-12)
    return dict(games=len(rows),methods=list(probs),absolute_tolerance=1e-12,history_through=cutoff,
                latest_issued_at=max(r['issued_at'] for r in rows),earliest_tip=min(r['start_utc'] for r in rows),
                lock_sha256=ref['lock_sha256'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('history','current','model','ledger','anchor','out'):
        parser.add_argument(key,type=Path)
    a=parser.parse_args()
    record(a.out,verify(a.history,a.current,a.model,a.ledger,a.anchor))
