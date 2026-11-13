"""Download CC BY 4.0 SportsDataverse NBA release CSVs. No account or key needed."""
import argparse
import csv
import hashlib
import io
import json
import math
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request, urlopen
from nba_games import ET, parse_time, validate_games
from nba_identity import team_code
from nba_readonly import TLS
from bdl_data import write_json

API = 'https://api.github.com/repos/sportsdataverse/sportsdataverse-data/releases/tags/espn_nba_schedules'
ROOT = 'https://github.com/sportsdataverse/sportsdataverse-data/releases/download/espn_nba_schedules/'
SOURCE = 'sportsdataverse_espn'
LICENSE = 'https://github.com/sportsdataverse/hoopR-nba-data/blob/main/LICENSE.md'


def read_public(url, limit=25_000_000):
    req = Request(url, headers={'Accept': '*/*', 'User-Agent': 'NBAQuantResearch/0.1'}, method='GET')
    with urlopen(req, context=TLS, timeout=60) as response:
        data = response.read(limit + 1)
    if len(data) > limit:
        raise ValueError('Public asset exceeded download size bound')
    return data


def boolean(value):
    return True if str(value).lower() == 'true' else False if str(value).lower() == 'false' else None


def final_score(value):
    number = float(value)
    if not math.isfinite(number) or number < 0 or not number.is_integer():
        raise ValueError('Invalid final score')
    return int(number)


def normalize_sdv(row, season, fetched_at, updated_at):
    # Only read scalar fields. Never eval the source's nested repr-style columns.
    all_star_codes = {'LEB', 'GIA', 'EAST', 'WEST', 'CHK', 'SHQ', 'CAN', 'KEN', 'STRIPES', 'STARS', 'WORLD'}
    if all(row[k] in all_star_codes for k in ('home_abbreviation', 'away_abbreviation')):
        raise ValueError('ALL_STAR_EXCLUDED')
    home, away = team_code(row['home_abbreviation']), team_code(row['away_abbreviation'])
    if not home or not away:
        if any(str(row[k]).strip().upper() in ('TBD', 'TBA', '') for k in ('home_abbreviation', 'away_abbreviation')):
            raise ValueError('UNRESOLVED_TEAMS')
        raise ValueError('UNRECOGNIZED_TEAM')
    if home == away:
        raise ValueError('DUPLICATE_TEAMS')
    if int(row['season']) != season:
        raise ValueError('SEASON_MISMATCH')
    if str(row['season_type']) == '1':
        raise ValueError('PRESEASON_EXCLUDED')
    start = parse_time(row['date'])
    name = row['status_type_name']
    if name in ('STATUS_POSTPONED', 'STATUS_CANCELED', 'STATUS_CANCELLED', 'STATUS_SUSPENDED', 'STATUS_DELAYED'):
        state = name.replace('STATUS_', '').lower().replace('cancelled', 'canceled')
    elif name.startswith('STATUS_FINAL') and boolean(row['status_type_completed']) is True:
        state = 'final'
    elif name == 'STATUS_SCHEDULED' and row['status_type_state'] == 'pre' and boolean(row['time_valid']) is True:
        state = 'scheduled'
    elif row['status_type_state'] == 'in':
        state = 'in_progress'
    else:
        state = 'unknown'
    home_score = final_score(row['home_score']) if state == 'final' else None
    away_score = final_score(row['away_score']) if state == 'final' else None
    if state == 'final' and home_score == away_score:
        raise ValueError('TIED_FINAL_SCORE')
    if state=='final':
        home_winner,away_winner=boolean(row.get('home_winner')),boolean(row.get('away_winner'))
        if ((home_winner is not None and home_winner!=(home_score>away_score)) or
                (away_winner is not None and away_winner!=(away_score>home_score))):
            raise ValueError('WINNER_FLAG_SCORE_CONFLICT')
    return dict(game_id=str(row['game_id']), source=SOURCE, season=season,
                date=start.astimezone(ET).date().isoformat(), start_utc=start.isoformat(),
                home=home, away=away, status=state, home_score=home_score, away_score=away_score,
                neutral=boolean(row['neutral_site']), postseason=str(row['season_type']) == '3',
                fetched_at_utc=fetched_at, source_updated_at_utc=updated_at)


def collect(start_season, end_season, directory, reader=read_public):
    if not 1994 <= start_season <= end_season <= 2100:
        raise ValueError('Invalid END-year season range')
    metadata = json.loads(reader(API, limit=5_000_000))
    assets = {a['name']: a for a in metadata['assets']}
    requested = []
    for season in range(start_season, end_season + 1):
        name = f'nba_schedule_{season}.csv'
        if name not in assets:
            raise ValueError(f'Season {season} has not been published; no silent substitution')
        asset = assets[name]
        if asset['browser_download_url'] != ROOT + name:
            raise ValueError('Unexpected public asset URL')
        expected = asset.get('digest', '')
        if not expected.startswith('sha256:') or len(expected) != 71:
            raise ValueError('SHA-256 digest missing from release metadata')
        requested.append((season, asset))
    def download(item):
        season, asset = item
        target = directory / 'raw' / asset['name']
        expected_hash = asset['digest'][7:]
        if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest() == expected_hash:
            content = target.read_bytes()
        else:
            content = reader(asset['browser_download_url'])
            if len(content) != asset['size'] or hashlib.sha256(content).hexdigest() != expected_hash:
                raise ValueError('Public data size/digest mismatch; do not use partial download')
            target.parent.mkdir(parents=True, exist_ok=True)
            temp = target.with_suffix('.csv.tmp')
            temp.write_bytes(content)
            temp.replace(target)
        print(f'Verified SportsDataverse {season}: {len(content):,} bytes', flush=True)
        return season, asset, content
    # Only independent public files; no authenticated traffic or rate-limit bypass.
    with ThreadPoolExecutor(max_workers=2) as pool:
        downloads = list(pool.map(download, requested))
    games, quarantine, manifest = [], [], []
    fetched_at = datetime.now(timezone.utc).isoformat()
    for season, asset, content in downloads:
        source_count = 0
        for row in csv.DictReader(io.StringIO(content.decode('utf-8-sig'))):
            source_count += 1
            try:
                games.append(normalize_sdv(row, season, fetched_at, asset['updated_at']))
            except (ValueError, KeyError, TypeError) as error:
                quarantine.append({'season': season, 'game_id': row.get('game_id'), 'reason': str(error)})
        manifest.append(dict(season=season, file=asset['name'], sha256=asset['digest'][7:],
                             bytes=asset['size'], source_updated_at_utc=asset['updated_at'], source_rows=source_count))
    validate_games(games)
    unexpected = [q for q in quarantine if q['reason'] not in ('UNRESOLVED_TEAMS', 'PRESEASON_EXCLUDED', 'ALL_STAR_EXCLUDED')]
    if unexpected:
        write_json(directory / 'quarantine.json', quarantine)
        raise ValueError('Unexpected invalid source rows. See quarantine.json; complete dataset not published.')
    dataset = dict(source=SOURCE, acquired_at_utc=fetched_at, completed_at_utc=datetime.now(timezone.utc).isoformat(),
                   pagination_complete=True, requested_start_season=start_season, requested_end_season=end_season,
                   license='CC BY 4.0', license_url=LICENSE, attribution='SportsDataverse / hoopR.nba authors; upstream ESPN',
                   transformations='Scalar schedule normalization; preseason and unresolved-team rows excluded.',
                   assets=manifest, excluded_rows=quarantine,
                   games=sorted(games, key=lambda g: (g['date'], g['game_id'])))
    write_json(directory / 'games.json', dataset)
    return dataset


def main():
    p = argparse.ArgumentParser(description=__doc__)
    now = datetime.now(ET)
    p.add_argument('--start-season', type=int, default=2023, help='Season END year')
    p.add_argument('--end-season', type=int, default=now.year + (now.month >= 10), help='Season END year')
    p.add_argument('--output', type=Path, default=Path('data/sdv'))
    args = p.parse_args()
    dataset = collect(args.start_season, args.end_season, args.output)
    print(f'Independent games: {len(dataset["games"])}; excluded rows: {len(dataset["excluded_rows"])}')


if __name__ == '__main__':
    try:
        main()
    except (ValueError, RuntimeError, OSError, KeyError) as exc:
        raise SystemExit('Public data collection stopped: ' + str(exc))
