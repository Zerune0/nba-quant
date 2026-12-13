"""Generate chronological NBA Elo priors for the matched archived market schedule."""
import argparse
import csv
import gzip
import io
import json
from itertools import groupby
from pathlib import Path

from nba_forecast import EloState
from nba_games import parse_time
from study_sources import record, save


def create(schedule, archive, out):
    finals = json.loads((archive/'independent-finals.json').read_bytes())['games']
    if not finals or len({g['game_id'] for g in finals})!=len(finals):
        raise ValueError('Missing or duplicate independent finals')
    wanted = {g['game_id']:g for g in finals}
    end = max(g['date'] for g in finals)
    source = json.loads(schedule.read_bytes())['games']
    history = sorted((g for g in source if g['status']=='final' and g['date']<=end),
                     key=lambda g:(g['date'],g['game_id']))
    state = EloState()
    matched, rows = [], []
    for _, group in groupby(history,key=lambda g:g['date']):
        batch = list(group)
        for g in batch:
            ref = wanted.get(g['game_id'])
            if not ref:
                continue
            if (any(g[k]!=ref[k] for k in ('date','home','away','home_score','away_score'))
                    or parse_time(g['start_utc'])!=parse_time(ref['start_utc'])):
                continue
            matched.append(ref)
            rows.append({**{k:g[k] for k in ('game_id','date','home','away')},
                         'selected_platt':state.predict_home(g)})
        state.fit(batch)
    if not rows:
        raise ValueError('No independent finals matched the chronological schedule')
    record(archive/'schedule/games.json',dict(games=matched))
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer,fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    save(out,gzip.compress(buffer.getvalue().encode(),mtime=0))
    print(f'{len(rows)}/{len(finals)} matched Elo priors')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('schedule','archive','out'):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    create(args.schedule,args.archive,args.out)
