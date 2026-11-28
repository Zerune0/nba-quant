"""Reconcile a timestamped local prediction file with a later independent NBA results snapshot."""
import argparse
import json
import math
from datetime import datetime,timezone
from pathlib import Path

from nba_games import parse_time,validate_games
from nba_elo_baseline import metrics
from study_sources import digest,record


def score(issued_path,games_path):
    raw=issued_path.read_bytes()
    issued=json.loads(raw)
    observed=parse_time(issued['received_at'])
    generated=parse_time(issued['issued_at'])
    now=datetime.now(timezone.utc)
    if generated>now or not 0<=(generated-observed).total_seconds()<=120:
        raise ValueError('Prediction too far from scoreboard observation')
    if digest((issued_path.parent/'scoreboard.json').read_bytes())!=issued['source_sha256']:
        raise ValueError('Scoreboard evidence differs')
    events={r['id']:r for r in json.loads((issued_path.parent/'scoreboard.json').read_bytes())['events']}
    data_raw=games_path.read_bytes()
    data=json.loads(data_raw)
    if data.get('source')!='sportsdataverse_espn' or data.get('pagination_complete') is not True:
        raise ValueError('Complete independent results required')
    completed=parse_time(data['completed_at_utc'])
    if completed>now:
        raise ValueError('Result dataset timestamp in future')
    games={g['game_id']:g for g in validate_games(data['games'])}
    output={}
    for kind in ('pregame','live'):
        resolved,pending=[],[]
        for row in issued[kind]:
            p=row['home_probability']
            if isinstance(p,bool) or not math.isfinite(p) or not 0<=p<=1:
                raise ValueError('Invalid issued probability')
            gid=row['game_id']
            g=games.get(gid)
            e=events.get(gid)
            if not e or e['status']['type']['state']!=('pre' if kind=='pregame' else 'in'):
                raise ValueError('Prediction type conflicts with saved scoreboard')
            if not g or g['status']!='final' or parse_time(data['completed_at_utc'])<=generated:
                pending.append(dict(game_id=gid,reason='awaiting_later_final'))
                continue
            start=parse_time(g['start_utc'])
            if ((g['home'],g['away'])!=(row['home'],row['away']) or parse_time(e['date'])!=start or
                    (kind=='pregame' and generated>=start) or not generated<parse_time(g['source_updated_at_utc'])<=completed):
                pending.append(dict(game_id=gid,reason='schedule_or_source_timestamp_mismatch'))
                continue
            resolved.append(dict(game_id=gid,p=row['home_probability'],home_win=int(g['home_score']>g['away_score'])))
        output[kind]=dict(scored=len(resolved),metrics=metrics([(r['p'],r['home_win']) for r in resolved]) if resolved else None,
                          rows=resolved,pending=pending)
    return dict(issued_sha256=digest(raw),results_snapshot_sha256=digest(data_raw),results=output,
                local_checked_at=datetime.now(timezone.utc).isoformat(),orders_submitted=0)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('issued','games','out'):
        p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args()
    record(a.out,score(a.issued,a.games))
