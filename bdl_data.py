"""Official BALLDONTLIE Games API, GET only, bounded pagination and free-tier pacing."""
import argparse
import getpass
import hashlib
import json
import os
import sys
import time
import tempfile
from datetime import date, datetime, timezone, timedelta
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import HTTPSHandler, Request, build_opener
from zoneinfo import ZoneInfo
from nba_games import normalize_bdl, validate_games
from nba_readonly import TLS
from polymates_account_check import NoRedirect

BASE = 'https://api.balldontlie.io'


class BDLClient:
    def __init__(self, key, interval=12.1):
        key = key.strip()
        if not key or key.startswith('pm_') or any(c.isspace() for c in key) or not key.isascii():
            raise ValueError('Use a BALLDONTLIE key, not a Polymates key. Input is not logged.')
        self._key = key
        self._opener = build_opener(NoRedirect(), HTTPSHandler(context=TLS))
        self.interval, self._last = max(12.1, interval), None

    def games_page(self, season, end_date, cursor=None):
        if not isinstance(season, int) or not 1946 <= season <= 2100:
            raise ValueError('Invalid season')
        date.fromisoformat(end_date)
        params = {'seasons[]': season, 'per_page': 100, 'end_date': end_date}
        if cursor is not None:
            if isinstance(cursor, bool) or not isinstance(cursor, int) or cursor < 0:
                raise ValueError('Invalid page cursor')
            params['cursor'] = cursor
        if self._last is not None:
            remaining = self.interval - (time.monotonic() - self._last)
            if remaining > 0:
                time.sleep(remaining)
        self._last = time.monotonic()
        # BDL requires raw Authorization key, not Bearer.
        req = Request(BASE + '/v1/games?' + urlencode(params),
                      headers={'Authorization': self._key, 'Accept': 'application/json'}, method='GET')
        try:
            with self._opener.open(req, timeout=30) as response:
                data = json.load(response)
        except HTTPError as exc:
            raise RuntimeError(f'BDL HTTP {exc.code}; stopped without automatic retry. Key and response are not logged.') from None
        except (URLError, OSError, ValueError):
            raise RuntimeError('BDL network/JSON failure; no credential details logged.') from None
        if not isinstance(data, dict) or not isinstance(data.get('data'), list) or not isinstance(data.get('meta'), dict):
            raise RuntimeError('Unexpected BDL response schema')
        return data


def write_bytes(path, content):
    """Publish a complete local snapshot; concurrent writers never share a temp file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp=None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent,prefix='.'+path.name+'.',suffix='.tmp',delete=False) as handle:
            temp=Path(handle.name)
            handle.write(content);handle.flush();os.fsync(handle.fileno())
        os.replace(temp,path)
    finally:
        if temp is not None:temp.unlink(missing_ok=True)


def write_json(path, value):
    write_bytes(path,json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False).encode('utf-8'))


def collect(client, start_season, end_season, end_date, directory):
    if not 1946 <= start_season <= end_season <= 2100:
        raise ValueError('Invalid season range')
    all_games, raw_hashes = [], []
    observed = datetime.now(timezone.utc).isoformat()
    for season in range(start_season, end_season + 1):
        cursor, seen = None, set()
        for page_number in range(200):
            # Raw local checkpoint files never include keys or headers.
            target = directory / 'raw' / f'bdl_{season}_{end_date}_{cursor if cursor is not None else "first"}.json'
            current = datetime.now(ZoneInfo('America/New_York'))
            current_start_season = current.year if current.month >= 10 else current.year - 1
            if target.exists() and season < current_start_season:
                cached = json.loads(target.read_text(encoding='utf-8'))
                payload, fetched_at = cached['payload'], cached['fetched_at_utc']
            else:
                payload = client.games_page(season, end_date, cursor)
                fetched_at = datetime.now(timezone.utc).isoformat()
                write_json(target, {'fetched_at_utc': fetched_at, 'payload': payload})
            raw_hashes.append({'file': target.name, 'sha256': hashlib.sha256(target.read_bytes()).hexdigest()})
            if not isinstance(payload.get('data'), list) or not isinstance(payload.get('meta'), dict):
                raise RuntimeError('Invalid cached page')
            for raw in payload['data']:
                if int(raw['season']) != season:
                    raise RuntimeError('Server returned a game outside requested season')
                game = normalize_bdl(raw)
                game['fetched_at_utc'] = fetched_at
                if game['date'] > end_date:
                    raise RuntimeError('Server returned a game after requested end date')
                all_games.append(game)
            print(f'BDL season {season}: page {page_number + 1}, records {len(payload["data"])}', flush=True)
            next_cursor = payload['meta'].get('next_cursor')
            if next_cursor is None:
                break
            if isinstance(next_cursor, bool) or not isinstance(next_cursor, int) or next_cursor in seen or not payload['data']:
                raise RuntimeError('Invalid/repeating cursor or incomplete pagination')
            seen.add(next_cursor)
            cursor = next_cursor
        else:
            raise RuntimeError('Pagination bound reached; incomplete data not published')
    validate_games(all_games)
    output = dict(source='balldontlie', acquired_at_utc=observed, completed_at_utc=datetime.now(timezone.utc).isoformat(),
                  requested_start_season=start_season, requested_end_season=end_season,
                  requested_end_date=end_date, pagination_complete=True,
                  note='Source completeness is not guaranteed by successful pagination; venue may be unknown.',
                  pages=raw_hashes, games=sorted(all_games, key=lambda g: (g['date'], g['game_id'])))
    write_json(directory / 'games.json', output)
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    year = datetime.now(ZoneInfo('America/New_York')).year
    p.add_argument('--start-season', type=int, default=2022)
    p.add_argument('--end-season', type=int, default=year)
    p.add_argument('--through', default=(datetime.now(ZoneInfo('America/New_York')).date() + timedelta(days=7)).isoformat(), help='Last date to request; defaults to seven days ahead for schedule matching')
    p.add_argument('--output', type=Path, default=Path('data/bdl'))
    args = p.parse_args()
    date.fromisoformat(args.through)
    if not sys.stdin.isatty():
        raise RuntimeError('Run in a terminal for hidden key input')
    key = getpass.getpass('BALLDONTLIE API key (hidden, not saved; NOT your Polymates key): ')
    client = BDLClient(key)
    del key
    result = collect(client, args.start_season, args.end_season, args.through, args.output)
    print(f'Complete: {len(result["games"])} independent games. Output: {args.output / "games.json"}')


if __name__ == '__main__':
    try:
        main()
    except (RuntimeError, ValueError, OSError, KeyError) as exc:
        raise SystemExit(str(exc))
