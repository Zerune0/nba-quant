"""Fetch bounded NBA book archives and public moneyline metadata using only GET."""
import argparse
import json
from pathlib import Path
from urllib.error import HTTPError, URLError

from nba_identity import team_code
from sdv_data import read_public
from study_sources import digest, record, save

SPEC = Path(__file__).resolve().parent/'experiments/2026-11-27/market_protocol.json'
GAMMA = 'https://gamma-api.polymarket.com/events/slug/'


def fetch_books(out):
    spec = json.loads(SPEC.read_bytes())
    files = []
    for day in spec['dates']:
        hour = spec['hour_utc']
        prefix = f'/v3.1/{day}/{hour}/'
        base = 'https://dl.pendulumflow.com'+prefix
        manifest_name = f'{day}T{hour}.manifest.json'
        manifest = read_public(base+manifest_name)
        save(out/manifest_name,manifest)
        assets = [f for f in json.loads(manifest)['files']
                  if f['role']=='lean' and f['category']=='sports' and f['sub_tag']=='nba']
        if not assets:
            assets = [f for f in json.loads(manifest)['files']
                      if f['role']=='lean' and f['category']=='sports' and f['sub_tag'] is None]
        if not assets:
            raise ValueError('No sports data listed: '+day)
        for f in assets:
            name = f['file']
            if Path(name).name!=name:
                raise ValueError('Invalid filename from archive')
            raw = read_public(base+name,limit=400_000_000)
            if digest(raw)!=f['sha256'] or len(raw)!=f['size']:
                raise ValueError('Book checksum differs: '+name)
            save(out/name,raw)
            files.append(dict(name=name,url=base+name,sha256=f['sha256'],bytes=len(raw)))
            print(name,len(raw),flush=True)
    record(out/'manifest.json',dict(source='PendulumFlow v3.1',license='CC BY-NC 4.0',files=files))


def fetch_events(root,out):
    spec=json.loads(SPEC.read_bytes())
    games=json.loads((root/'schedule/games.json').read_bytes())['games']
    log=[]
    for g in games:
        if g['date'] not in spec['dates'] or g['status']!='final':
            continue
        # Polymarket event slugs use consensus NBA three-letter abbreviations.
        slug = f"nba-{g['away'].lower()}-{g['home'].lower()}-{g['date']}"
        url=GAMMA+slug
        try:
            raw=read_public(url)
            event=json.loads(raw)
            if event['slug']!=slug:
                raise ValueError('Event identity mismatch')
            save(out/(g['game_id']+'.json'),raw)
            log.append(dict(game_id=g['game_id'],url=url,sha256=digest(raw)))
        except (HTTPError,URLError,ValueError) as exc:
            log.append(dict(game_id=g['game_id'],url=url,error=str(exc)))
    record(out/'manifest.json',log)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('kind',choices=['books','events'])
    p.add_argument('out',type=Path)
    p.add_argument('--data',type=Path)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    if a.kind=='books':
        fetch_books(a.out)
    else:
        fetch_events(a.data,a.out)
