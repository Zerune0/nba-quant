"""Point-in-time NBA features. Build every team's inputs before applying that day's finals."""
import ast
import csv
import io
import json
import math
import re
from collections import defaultdict, deque
from datetime import date
from itertools import groupby

import pyarrow.parquet as pq

from nba_calibration import logit
from nba_forecast import EloState
from nba_games import validate_games
from nba_identity import team_code
from study_sources import digest


def quarter_values(cell):
    # Upstream CSV uses whitespace between dictionaries, not JSON array commas.
    if not cell or len(cell) > 3500:
        return []
    try:
        items = ast.literal_eval(re.sub(r'}\s+{', '}, {', cell))
        values = []
        for index, item in enumerate(items, 1):
            value = item['value']
            if item.get('period', index) != index or not isinstance(value, (int, float)) or not 0 <= value <= 100 or int(value) != value:
                return []
            values.append(int(value))
        return values
    except (ValueError, SyntaxError, TypeError, KeyError):
        return []


def verified_bytes(path, expected):
    raw = path.read_bytes()
    if digest(raw) != expected:
        raise ValueError(f'Input checksum mismatch: {path.name}')
    return raw


def inputs(root, through, prediction_games=()):
    """Final scores are used only to update history or score the separate target."""
    dataset = json.loads((root/'schedule/games.json').read_bytes())
    if not dataset['pagination_complete']:
        raise ValueError('Incomplete schedule')
    games = [g for g in validate_games(dataset['games']) if g['status'] == 'final' and g['date'] <= through]
    games.extend(prediction_games)
    eligible = {g['game_id']: g for g in games if g['status'] == 'final'}
    periods = {}
    for asset in dataset['assets']:
        raw = verified_bytes(root/'schedule/raw'/asset['file'], asset['sha256'])
        for r in csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))):
            game = eligible.get(r['game_id'])
            if game is None:
                continue
            h, a = (quarter_values(r[side+'_linescores']) for side in ('home','away'))
            if len(h) == len(a) >= 4 and sum(h) == game['home_score'] and sum(a) == game['away_score']:
                periods[game['game_id']] = [sum(h[:q])-sum(a[:q]) for q in (1,2,3)]
    boxes = defaultdict(dict)
    columns = ['game_id','team_abbreviation','athlete_id','athlete_display_name','minutes','points','athlete_position_abbreviation','starter']
    manifest = json.loads((root/'players/manifest.json').read_bytes())
    if {f['season'] for f in manifest['files']} != {a['season'] for a in dataset['assets']}:
        raise ValueError('Season coverage differs across feeds')
    for asset in manifest['files']:
        raw = verified_bytes(root/'players'/asset['name'], asset['sha256'])
        for r in pq.read_table(io.BytesIO(raw), columns=columns).to_pylist():
            gid = str(r['game_id'])
            game = eligible.get(gid)
            if game is None:
                continue
            team = team_code(r['team_abbreviation'])
            if team not in (game['home'], game['away']):
                raise ValueError('Player box team mismatch: ' + gid)
            minutes = r['minutes'] or 0
            points = r['points'] or 0
            if r['athlete_id'] is None and not r['athlete_display_name'] and not minutes and not points and not r['starter']:
                continue  # Verified empty ESPN roster placeholder, contributes no player minutes or points.
            if not math.isfinite(minutes) or minutes < 0 or points < 0 or r['athlete_id'] is None:
                raise ValueError('Invalid box values: ' + gid)
            key = r['athlete_id']
            players = boxes[(gid,team)]
            row = (minutes, points, r['athlete_position_abbreviation'] or '', bool(r['starter']))
            if key in players and players[key] != row:
                raise ValueError('Conflicting athlete rows: ' + gid)
            players[key] = row
    return games, periods, boxes


def rotation(history, window):
    """Last team box supplies known roster; missing appearances count as zero projected minutes."""
    if not history or not history[-1]:
        return None
    recent = list(history)[-window:]
    amounts = defaultdict(float)
    for athlete, (_, _, position, _) in history[-1].items():
        mins = sum(box.get(athlete,(0,))[0] for box in recent) / len(recent)
        prior = [box[athlete] for box in history if athlete in box]
        # Shrink short histories toward 0.45 points/minute with a 40-minute prior.
        rate = (18 + sum(line[1] for line in prior)) / (40 + sum(line[0] for line in prior))
        group = 'guard' if position in ('G','PG','SG') else 'center' if position == 'C' else 'forward'
        amounts[group] += mins * rate
        amounts['minutes'] += mins
    if amounts['minutes'] < 180:
        return None
    return {key: amounts[key] * 240 / amounts['minutes'] for key in ('guard','center','forward')}


def build(root, through, prediction_games=()):
    games, periods, boxes = inputs(root, through, prediction_games)
    state = EloState()
    margins = defaultdict(lambda: deque(maxlen=10))
    rosters = defaultdict(lambda: deque(maxlen=10))
    season_by_team, last = {}, {}
    output = []
    for day, chunk in groupby(sorted(games,key=lambda g:(g['date'],g['game_id'])),key=lambda g:g['date']):
        daily = list(chunk)
        teams = [g[side] for g in daily for side in ('home','away')]
        if len(set(teams)) != len(teams):
            raise ValueError('Duplicate team on game day: ' + day)
        today = date.fromisoformat(day)
        for g in daily:
            h, a = g['home'], g['away']
            for t in (h,a):
                if season_by_team.get(t) != g['season']:
                    margins[t].clear()
                    rosters[t].clear()
                season_by_team[t] = g['season']
            rest = {t:min(4,(today-last[t]).days) if t in last else 3 for t in (h,a)}
            p = state.predict_home(g)
            gid = g['game_id']
            row = dict(game_id=gid, date=day, season=g['season'], home=h, away=a,
                       elo=p, elo_logit=logit(p), rest=rest[h]-rest[a], neutral=int(g.get('neutral') is True),
                       b2b=int(rest[h]==1)-int(rest[a]==1), start_utc=g['start_utc'],
                       result=int(g['home_score']>g['away_score']) if g['status']=='final' else None,
                       quarter_margins=periods.get(gid,[]))
            for n in (3,10):
                form = [list(margins[t])[-n:] for t in (h,a)]
                row[f'form{n}'] = sum(form[0])/max(len(form[0]),1)-sum(form[1])/max(len(form[1]),1)
            for n in (1,3):
                home, away = (rotation(rosters[t],n) for t in (h,a))
                valid = home is not None and away is not None
                row[f'roster{n}'] = int(valid)
                for pos in ('guard','center','forward'):
                    row[f'{pos}{n}'] = home[pos]-away[pos] if valid else 0.
                row[f'player{n}'] = sum(row[f'{pos}{n}'] for pos in ('guard','center','forward'))
            output.append(row)
        finals = [g for g in daily if g['status']=='final']
        state.fit(finals)
        for g in finals:
            for side, sign in [('home',1),('away',-1)]:
                team = g[side]
                last[team] = today
                margins[team].append(sign*(g['home_score']-g['away_score']))
                rosters[team].append(boxes.get((g['game_id'],team),{}))
    return output
