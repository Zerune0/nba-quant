"""Collect and audit additional SportsDataverse NBA tables, preserving their observation times."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import pyarrow.parquet as pq

from sdv_data import LICENSE, read_public
from study_sources import digest, record, save

RELEASE = 'https://api.github.com/repos/sportsdataverse/sportsdataverse-data/releases/tags/'
DOWNLOAD = 'https://github.com/sportsdataverse/sportsdataverse-data/releases/download/'
TABLES = {'pbp':'play_by_play', 'injuries':'injuries', 'game_rosters':'game_rosters',
          'depthcharts':'depthcharts', 'team_boxscores':'team_box'}


def collect(directory,start,end):
    tasks=[]
    for tag,prefix in TABLES.items():
        release = 'espn_nba_'+tag
        assets = json.loads(read_public(RELEASE+release))['assets']
        for season in range(start,end+1):
            name = f'{prefix}_{season}.parquet'
            found = [a for a in assets if a['name']==name]
            if not found and tag in ('injuries','depthcharts'):
                tasks.append((tag,season,name,None))
                continue
            if len(found)!=1 or found[0]['browser_download_url']!=DOWNLOAD+release+'/'+name:
                raise ValueError('Missing or ambiguous release asset: '+name)
            tasks.append((tag,season,name,found[0]))

    def fetch(task):
        tag,season,name,asset = task
        if asset is None:
            return dict(table=tag,season=season,state='not_published')
        raw = read_public(asset['browser_download_url'],limit=80_000_000)
        sha = digest(raw)
        if asset['digest']!='sha256:'+sha or len(raw)!=asset['size']:
            raise ValueError('Asset checksum or size differs: '+name)
        save(directory/name,raw)
        table = pq.ParquetFile(directory/name)
        return dict(table=tag,season=season,state='verified',file=name,rows=table.metadata.num_rows,
                    columns=table.schema_arrow.names,sha256=sha,url=asset['browser_download_url'],
                    updated_at=asset['updated_at'],fetched_at=datetime.now(timezone.utc).isoformat())
    with ThreadPoolExecutor(max_workers=2) as pool:
        files = list(pool.map(fetch,tasks))
    record(directory/'manifest.json',dict(license=LICENSE,attribution='SportsDataverse / hoopR; ESPN',files=files))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--start',type=int,default=2021)
    p.add_argument('--end',type=int,default=2027)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    collect(args.out,args.start,args.end)
