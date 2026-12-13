"""One-shot acquisition of dated native books, independent finals and event metadata."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from urllib.error import URLError

from nba_result_snapshot import finals, url
from sdv_data import read_public
from study_market_data import GAMMA, SPEC
from study_sources import digest, record, save


def get(path, source, maximum):
    if not path.exists():
        save(path,read_public(source,limit=maximum))
    return path.read_bytes()


def acquire(spec, root, metadata_only=False):
    extended=json.loads(spec.read_bytes())
    original=json.loads(SPEC.read_bytes())
    if extended['exclude_original_dates']!=original['dates']:
        raise ValueError('Original cohort exclusion does not match')
    start,end=map(date.fromisoformat,(extended['first_date'],extended['last_date']))
    dates=[start+timedelta(days=i) for i in range((end-start).days+1)]
    dates=[d for d in dates if d.isoformat() not in original['dates']]
    hour=original['hour_utc']

    def one_day(day):
        y=day.isoformat()
        games=[]
        archived=[]
        gaps=[]
        try:
            out=root/'finals'/y
            receipt=out/'receipt.json'
            if not receipt.exists():
                requested=datetime.now(timezone.utc)
                raw=get(out/'scoreboard.json',url(day),8_000_000)
                record(receipt,dict(date=y,url=url(day),sha256=digest(raw),
                    requested_at=requested.isoformat(),received_at=datetime.now(timezone.utc).isoformat()))
            games=finals(receipt)['games']
        except (OSError,URLError,ValueError,KeyError) as exc:
            gaps.append(dict(date=y,stage='independent_final',error=str(exc)))
        if games and not metadata_only:
            try:
                base=f'https://dl.pendulumflow.com/v3.1/{y}/{hour}/'
                path=root/'market-books'/f'{y}T{hour}.manifest.json'
                manifest=json.loads(get(path,base+path.name,8_000_000))['files']
                eligible=[f for f in manifest if f['role']=='lean' and f['category']=='sports']
                nba=[f for f in eligible if f['sub_tag']=='nba']
                picked=nba or [f for f in eligible if f['sub_tag'] is None]
                if not picked:
                    raise ValueError('No published NBA or general sports book shard')
                for item in picked:
                    file=item['file']
                    if file!=Path(file).name:
                        raise ValueError('Unexpected archive filename')
                    raw=get(root/'market-books'/file,base+file,400_000_000)
                    sha=digest(raw)
                    if sha!=item['sha256'] or len(raw)!=item['size']:
                        raise ValueError('Native archive checksum mismatch')
                    archived.append(dict(name=file,sha256=sha,url=base+file))
            except (OSError,URLError,ValueError,KeyError) as exc:
                gaps.append(dict(date=y,stage='book_archive',error=str(exc)))
        events=[]
        for g in games:
            if not archived and not metadata_only:
                break
            gid=g['game_id']
            slug=f"nba-{g['away'].lower()}-{g['home'].lower()}-{g['date']}"
            source=GAMMA+slug
            try:
                raw=get(root/'events'/f'{gid}.json',source,8_000_000)
                if json.loads(raw)['slug']!=slug:
                    raise ValueError('Event identity mismatch')
                events.append(dict(game_id=gid,url=source,sha256=digest(raw)))
            except (OSError,URLError,ValueError,KeyError) as exc:
                events.append(dict(game_id=gid,url=source,error=str(exc)))
        print(y,len(games),len(archived),len(events),flush=True)
        return games,archived,events,gaps

    with ThreadPoolExecutor(max_workers=3) as pool:
        collected=list(pool.map(one_day,dates))
    games,archived,events,gaps=map(lambda xs:sum(xs,[]),zip(*collected))
    record(root/'independent-finals.json',dict(games=games,requested_dates=[x.isoformat() for x in dates],gaps=gaps))
    record(root/'market-books/manifest.json',dict(files=archived,source='PendulumFlow v3.1',license='CC BY-NC 4.0'))
    record(root/'events/manifest.json',events)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('protocol',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--metadata-only',action='store_true')
    args=parser.parse_args()
    acquire(args.protocol,args.out,args.metadata_only)
