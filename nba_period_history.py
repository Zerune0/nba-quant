"""Audit retrospective NBA period boundaries against independent ESPN finals."""
import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import URLError

from nba_expand_history_sources import get
from nba_games import parse_time
from study_sources import digest, record

SUMMARY = 'https://site.api.espn.com/apis/site/v2/sports/basketball/nba/summary?event='
BOUNDARIES = {i: f'End of the {name} Quarter' for i, name in enumerate(('1st', '2nd', '3rd'), 1)}


def boundaries(doc, game):
    gid = game['game_id']
    header = doc['header']
    competition, = header['competitions']
    if (str(header['id']) != gid or str(competition['id']) != gid
            or not competition['status']['type']['completed']):
        raise ValueError('summary_identity_or_status')
    sides = {x['homeAway']: x for x in competition['competitors']}
    for side, team in sides.items():
        if int(team['score']) != game[f'{side}_score']:
            raise ValueError('summary_final_score_mismatch')
    start = parse_time(competition['date'])
    plays = doc['plays']
    result = []
    for period, boundary in BOUNDARIES.items():
        matches = [(i, p) for i, p in enumerate(plays) if p['period']['number'] == period and p['text'] == boundary]
        if len(matches) != 1:
            raise ValueError(f'q{period}_missing_or_duplicate_boundary')
        index, play = matches[0]
        stamp = parse_time(play['wallclock'])
        following = next((p for p in plays[index + 1:] if p['period']['number'] > period), None)
        if (not following or stamp <= start or parse_time(following['wallclock']) <= stamp
                or play['clock']['displayValue'] not in ('0:00', '0.0', '0:00.0')):
            raise ValueError(f'q{period}_invalid_boundary_clock')
        if result and stamp <= parse_time(result[-1]['source_at']):
            raise ValueError(f'q{period}_nonmonotonic_boundary')
        result.append(dict(period=period, source_at=stamp.isoformat(), index=index,
                           event_id=str(play['id']), next_period_source_at=following['wallclock'],
                           score=[play['homeScore'], play['awayScore']]))
    return result


def audit(finals, cache, out, allow_fetch):
    games = json.loads(finals.read_bytes())['games']

    def inspect(game):
        gid = game['game_id']
        path = cache / f'{gid}.json'
        try:
            if not path.exists() and not allow_fetch:
                raise ValueError('missing_local_summary')
            raw = get(path, SUMMARY + gid, 4_000_000)
            result = boundaries(json.loads(raw), game)
            return dict(game_id=gid, checkpoints=result, url=SUMMARY + gid, sha256=digest(raw))
        except (OSError, URLError, ValueError, KeyError, TypeError) as exc:
            return dict(game_id=gid, gap=str(exc))

    with ThreadPoolExecutor(max_workers=6) as pool:
        rows = list(pool.map(inspect, games))
    receipt = dict(candidates=len(games), with_three_boundaries=sum('checkpoints' in r for r in rows),
                   gap_counts=dict(Counter(r['gap'] for r in rows if 'gap' in r)),
                   sports_feed_receive_time_available=False, rows=rows)
    record(out, receipt)
    print({key: value for key, value in receipt.items() if key != 'rows'})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('finals', type=Path)
    parser.add_argument('cache', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--fetch-once', action='store_true')
    args = parser.parse_args()
    audit(args.finals, args.cache, args.out, args.fetch_once)
