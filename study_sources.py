"""Archive licensed player boxscores and read-only public observations in new directories."""
import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError

from nba_readonly import BASE
from sdv_data import LICENSE, read_public


def digest(data):
    return hashlib.sha256(data).hexdigest()


def save(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as handle:
        handle.write(content)


def record(path, value):
    save(path, (json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n').encode())


def players(directory, seasons):
    tag = 'espn_nba_player_boxscores'
    root = 'https://github.com/sportsdataverse/sportsdataverse-data/releases/download/' + tag + '/'
    release = json.loads(read_public('https://api.github.com/repos/sportsdataverse/sportsdataverse-data/releases/tags/' + tag))
    assets = {asset['name']: asset for asset in release['assets']}

    def fetch(season):
        name = f'player_box_{season}.parquet'
        asset = assets[name]
        url = root + name
        if asset['browser_download_url'] != url:
            raise ValueError('Unexpected asset URL')
        data = read_public(url)
        sha = digest(data)
        if 'sha256:' + sha != asset['digest'] or len(data) != asset['size']:
            raise ValueError('Player boxscore asset integrity failure')
        save(directory / name, data)
        return dict(season=season, name=name, url=url, sha256=sha, bytes=len(data), updated_at=asset['updated_at'])

    with ThreadPoolExecutor(max_workers=2) as pool:
        files = list(pool.map(fetch, seasons))
    record(directory / 'manifest.json', dict(source='SportsDataverse / hoopR; upstream ESPN',
           license_url=LICENSE, files=files, fetched_at=datetime.now(timezone.utc).isoformat()))


def observe(directory, injury_pdf):
    import re
    urls = dict(platform='https://poly.floatingkeys.com/', platform_docs='https://poly.floatingkeys.com/developers',
                markets=BASE + '/api/events?tag=nba&limit=1',
                scoreboard='https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard',
                injuries='https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries')
    if injury_pdf:
        if not re.fullmatch(r'https://ak-static\.cms\.nba\.com/referee/injury/Injury-Report_[0-9_-]+[AP]M\.pdf', injury_pdf):
            raise ValueError('Official NBA injury PDF URL required')
        urls['official_injuries'] = injury_pdf
    audit = {}
    for kind, url in urls.items():
        entry = dict(url=url, method='GET', requested_at=datetime.now(timezone.utc).isoformat())
        try:
            raw = read_public(url)
            ext = 'html' if kind.startswith('platform') else 'pdf' if kind == 'official_injuries' else 'json'
            if ext == 'json':
                json.loads(raw)
            if ext == 'pdf' and not raw.startswith(b'%PDF-'):
                raise ValueError('Invalid PDF')
            save(directory / (kind + '.' + ext), raw)
            entry.update(status=200, sha256=digest(raw), bytes=len(raw))
        except (HTTPError, URLError, ValueError) as error:
            entry.update(status=getattr(error,'code',None), failure=str(error))
        entry['received_at'] = datetime.now(timezone.utc).isoformat()
        audit[kind] = entry
    record(directory / 'receipt.json', audit)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('kind', choices=['players','observe'])
    parser.add_argument('output', type=Path)
    parser.add_argument('--seasons', type=int, nargs='+', default=list(range(2021,2028)))
    parser.add_argument('--injury-pdf')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    if args.kind == 'players':
        players(args.output, args.seasons)
    else:
        observe(args.output, args.injury_pdf)
