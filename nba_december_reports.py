"""Collect December 2025 NBA official afternoon injury report snapshots."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timezone
from pathlib import Path
from urllib.error import HTTPError

from nba_injury_archive import BASE
from nba_injury_index import parse_report
from sdv_data import read_public
from study_sources import digest, record, save


def run(out):
    out.mkdir(parents=True,exist_ok=True)
    def download(day):
        slot='03PM' if day.day<=21 else '01_00PM'
        name=f'Injury-Report_{day}_{slot}.pdf'
        url=BASE+name
        old=out/f'{day}.json'
        if old.exists():
            saved=json.loads(old.read_bytes())
            if saved['url']!=url or (saved['status']==200 and digest((out/name).read_bytes())!=saved['sha256']):
                raise ValueError(f'Archived report changed: {day}')
            return saved
        row=dict(day=day.isoformat(),url=url)
        try:
            raw=read_public(url,limit=3_000_000)
        except HTTPError as exc:
            if exc.code not in (403,404):
                raise
            row['status']=exc.code
        else:
            if not raw.startswith(b'%PDF-'):
                raise ValueError(f'Unexpected data: {day}')
            save(out/name,raw)
            row.update(status=200,file=name,sha256=digest(raw),bytes=len(raw))
        row['fetched_at']=datetime.now(timezone.utc).isoformat()
        record(old,row)
        return row
    with ThreadPoolExecutor(max_workers=2) as pool:
        rows=list(pool.map(download,[date(2025,12,d) for d in range(1,32)]))
    record(out/'manifest.json',dict(source='NBA Official Injury Report',entries=rows))


def index(out, schedule, destination):
    games={(g['date'],g['away'],g['home']):g for g in json.loads(schedule.read_bytes())['games']
           if g['season']==2026 and g['status']=='final'}
    rows,failures=[],[]
    for entry in json.loads((out/'manifest.json').read_bytes())['entries']:
        if entry['status']!=200:
            failures.append(dict(day=entry['day'],status=entry['status']))
            continue
        try:
            parsed=parse_report(out/entry['file'],entry,games)
            allowed={'15:30','15:45'} if entry['day']<='2025-12-21' else {'13:00'}
            if any(datetime.fromisoformat(r['published_at']).strftime('%H:%M') not in allowed for r in parsed):
                raise ValueError('Unexpected report slot')
        except ValueError as exc:
            failures.append(dict(day=entry['day'],error=str(exc)))
            continue
        rows.extend(parsed)
    record(destination,dict(rows=rows,failures=failures))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--schedule',type=Path)
    p.add_argument('--index',type=Path)
    a=p.parse_args()
    if a.schedule and a.index:
        index(a.out,a.schedule,a.index)
    else:
        run(a.out)
