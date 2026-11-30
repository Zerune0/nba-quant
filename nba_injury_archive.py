"""Archive one official November 2025 NBA injury-report snapshot per day; preserve HTTP failures."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from urllib.error import HTTPError

from nba_games import ET
from sdv_data import read_public
from study_sources import digest, record, save

BASE='https://ak-static.cms.nba.com/referee/injury/'


def acquire(out):
    def fetch(day):
        name=f'Injury-Report_{day}_05PM.pdf'
        url=BASE+name
        try:
            content=read_public(url,limit=3_000_000)
        except HTTPError as exc:
            if exc.code not in (403,404):
                raise
            return dict(day=day.isoformat(),url=url,status=exc.code)
        if not content.startswith(b'%PDF-'):
            raise ValueError('Invalid report: '+name)
        save(out/name,content)
        return dict(day=day.isoformat(),url=url,status=200,file=name,sha256=digest(content),
                    bytes=len(content),fetched_at=datetime.now(timezone.utc).isoformat())
    days=[date(2025,11,i) for i in range(1,31)]
    with ThreadPoolExecutor(max_workers=2) as pool:
        entries=list(pool.map(fetch,days))
    record(out/'manifest.json',dict(source='NBA Official Injury Report',entries=entries))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    args=parser.parse_args()
    args.directory.mkdir(parents=True,exist_ok=False)
    acquire(args.directory)
