"""Score both forecasts against the same later final results using a frozen batch of game hashes."""
import argparse
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from nba_games import parse_time, validate_games
from nba_result_snapshot import finals
from nba_walkforward_verify import scores
from study_sources import digest, record


def reconcile(ledger, anchor, source, now):
    expected=json.loads(anchor.read_bytes())
    data=json.loads(source.read_bytes())
    is_scoreboard=data.get('source')=='espn_scoreboard'
    if is_scoreboard:
        data=finals(source)
    elif data.get('source')!='sportsdataverse_espn' or data.get('pagination_complete') is not True:
        raise ValueError('Recognized complete independent schedule required')
    observed=parse_time(data['completed_at_utc'])
    if observed>now:
        raise ValueError('Result observation in future')
    games={g['game_id']:g for g in validate_games(data['games'])}
    resolved=[]
    pending={}
    methods=('lightgbm','logistic','lightgbm_platt')
    for gid,sha in expected['game_sha256'].items():
        raw=(ledger/(gid+'.json')).read_bytes()
        if digest(raw)!=sha:
            raise ValueError('Archived forecast changed: '+gid)
        row=json.loads(raw)
        start=parse_time(row['start_utc'])
        issued=parse_time(row['issued_at'])
        if (row['game_id']!=gid or row['lock_sha256']!=expected['lock_sha256']
                or issued+timedelta(minutes=60)>start or issued>now):
            raise ValueError('Invalid pregame freeze')
        g=games.get(gid)
        if not g or g['status']!='final' or observed<=start:
            pending[gid]='awaiting_later_final'
            continue
        result_at=observed if is_scoreboard else parse_time(g['source_updated_at_utc'])
        if ((g['home'],g['away'],g['date'])!=(row['home'],row['away'],row['date'])
                or parse_time(g['start_utc'])!=start or not start<result_at<=observed):
            pending[gid]='schedule_or_final_timestamp_mismatch'
            continue
        resolved.append(dict(game_id=gid,result=int(g['home_score']>g['away_score']),**{k:row[k] for k in methods}))
    return dict(n_issued=len(expected['game_sha256']),n_scored=len(resolved),unresolved=pending,
                scores={k:scores(resolved,k) for k in methods} if resolved else None,rows=resolved,
                lock_sha256=expected['lock_sha256'],anchor_sha256=digest(anchor.read_bytes()),
                results_sha256=digest(source.read_bytes()),source=data['source'],checked_at=now.isoformat())


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('ledger','anchor','schedule','out'):
        p.add_argument(key,type=Path)
    a=p.parse_args()
    record(a.out,reconcile(a.ledger,a.anchor,a.schedule,datetime.now(timezone.utc)))
