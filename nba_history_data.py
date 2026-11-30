"""Expand the research corpus without modifying existing release bytes or normalized observations."""
import argparse
import csv
import io
import json
import os
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from nba_games import validate_games
from sdv_data import API, LICENSE, ROOT, SOURCE, normalize_sdv, read_public
from study_sources import digest, record, save


def load(path):
    return json.loads(path.read_bytes())


def legacy_normalize(row, year, retrieved, updated):
    row = row.copy()
    for side in ('home','away'):
        if row[side+'_abbreviation'] == 'NJ':
            if year > 2012 or row.get(side+'_id') != '17' or row[side+'_display_name'] != 'New Jersey Nets':
                raise ValueError('Unverified New Jersey franchise')
            row[side+'_abbreviation'] = 'BKN'
    names={row['home_display_name'],row['away_display_name']}
    headline=row.get('notes_headline','').upper()
    if headline=='RISING STARS' and names=={'USA','World'}:
        raise ValueError('RISING_STARS_EXCLUDED')
    if headline=='NBA ALL-STAR GAME' and names=={'Team Stephen','Team LeBron'}:
        raise ValueError('ALL_STAR_EXCLUDED')
    return normalize_sdv(row,year,retrieved,updated)


def feature_view(root, target, last_season=2026):
    """Create a derived view for the frozen feature reader, retaining every source byte."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    if target.exists():
        raise FileExistsError(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        stage=Path(tmp)/'view'
        (stage/'schedule/raw').mkdir(parents=True)
        schedule=load(root/'schedule/games.json')
        schedule['games']=[g for g in schedule['games'] if g['season']<=last_season]
        schedule['assets']=[a for a in schedule['assets'] if a['season']<=last_season]
        schedule['excluded_rows']=[r for r in schedule['excluded_rows'] if r.get('season',last_season)<=last_season]
        schedule['requested_end_season']=min(last_season,schedule['requested_end_season'])
        changes=[]
        for g in schedule['games']:
            if g['game_id']=='401161536' and g['start_utc']=='2020-03-01T12:30:00+00:00':
                if (g['away'],g['home'])!=('GSW','PHX'):
                    raise ValueError('Unexpected teams for verified schedule correction')
                changes.append(dict(game_id=g['game_id'],old_tip=g['start_utc'],
                    corrected_actual_tip='2020-03-01T02:10:00+00:00',
                    evidence='https://statsdmz.nba.com/pdfs/20200229/20200229_GSWPHX_book.pdf'))
                g.update(date='2020-02-29',start_utc='2020-03-01T02:10:00+00:00')
        for asset in schedule['assets']:
            path=Path('schedule/raw')/asset['file']
            raw=(root/path).read_bytes()
            if digest(raw)!=asset['sha256']:
                raise ValueError(f'Input checksum mismatch: {path}')
            reader=csv.DictReader(io.StringIO(raw.decode('utf-8-sig')))
            missing=[k for k in ('home_linescores','away_linescores') if k not in reader.fieldnames]
            if not missing:
                os.link(root/path,stage/path)
                continue
            output=io.StringIO()
            writer=csv.DictWriter(output,fieldnames=reader.fieldnames+missing)
            writer.writeheader()
            writer.writerows(reader)
            content=output.getvalue().encode()
            save(stage/path,content)
            changes.append(dict(file=asset['file'],added_empty_columns=missing,source_sha256=asset['sha256'],
                                derived_sha256=digest(content)))
            asset.update(sha256=digest(content),bytes=len(content))
        record(stage/'schedule/games.json',schedule)
        for folder in ('players','context'):
            doc=load(root/folder/'manifest.json')
            doc['files']=[a for a in doc['files'] if a['season']<=last_season]
            (stage/folder).mkdir()
            if folder=='context':
                doc['files']=[a for a in doc['files'] if a['table']=='team_boxscores']
            for a in doc['files']:
                name=a['name' if folder=='players' else 'file']
                src=root/folder/name
                dst=stage/folder/name
                if digest(src.read_bytes())!=a['sha256']:
                    raise ValueError(f'Input checksum mismatch: {src}')
                if a['season']>2012:
                    os.link(src,dst)
                    continue
                t=pq.read_table(src)
                mask=pc.equal(t['team_abbreviation'],'NJ')
                matched=t.filter(mask)
                if not matched.num_rows:
                    os.link(src,dst)
                    continue
                if matched['team_id'].unique().to_pylist()!=[17] or matched['team_display_name'].unique().to_pylist()!=['New Jersey Nets']:
                    raise ValueError('Unverified historic boxscore identity')
                idx=t.schema.get_field_index('team_abbreviation')
                values=pc.if_else(mask,pa.scalar('BKN',type=t.column(idx).type),t.column(idx))
                pq.write_table(t.set_column(idx,t.schema.field(idx),values),dst,compression='zstd')
                new_hash=digest(dst.read_bytes())
                changes.append(dict(file=name,rows=matched.num_rows,source_sha256=a['sha256'],derived_sha256=new_hash))
                a.update(sha256=new_hash,bytes=dst.stat().st_size)
            record(stage/folder/'manifest.json',doc)
        record(stage/'derivation.json',dict(source_inventory_sha256=digest((root/'inventory.json').read_bytes()),
               change='Canonical franchise ID 17 and explicit missing historical quarter columns',assets=changes))
        stage.rename(target)


def schedules(directory,first,last):
    if not 1994<=first<=last<=2100:
        raise ValueError('Invalid season range')
    if (directory/'games.json').exists():
        raise FileExistsError('Choose a new directory for a new snapshot')
    published=json.loads(read_public(API,limit=5_000_000))
    assets={a['name']:a for a in published['assets']}
    games,excluded,manifest=[],[],[]
    stamp=datetime.now(timezone.utc).isoformat()
    for year in range(first,last+1):
        name=f'nba_schedule_{year}.csv'
        a=assets[name]
        path=directory/'raw'/name
        if a['browser_download_url']!=ROOT+name:
            raise ValueError('Unexpected schedule URL')
        raw=path.read_bytes() if path.exists() else read_public(ROOT+name)
        sha=digest(raw)
        if a['digest']!='sha256:'+sha or len(raw)!=a['size']:
            raise ValueError('Schedule release mismatch: '+name)
        if not path.exists():
            save(path,raw)
        count=0
        for row in csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))):
            count+=1
            try:
                games.append(legacy_normalize(row,year,stamp,a['updated_at']))
            except ValueError as exc:
                if str(exc) not in {'PRESEASON_EXCLUDED','UNRESOLVED_TEAMS','ALL_STAR_EXCLUDED','RISING_STARS_EXCLUDED'}:
                    raise ValueError(f'{name} / {row["game_id"]}: {exc}') from exc
                excluded.append(dict(game_id=row['game_id'],season=year,reason=str(exc)))
        manifest.append(dict(season=year,file=name,sha256=sha,bytes=len(raw),source_rows=count,
                             source_updated_at_utc=a['updated_at']))
    validate_games(games)
    record(directory/'games.json',dict(source=SOURCE,license='CC BY 4.0',license_url=LICENSE,
           attribution='SportsDataverse / hoopR; upstream ESPN',acquired_at_utc=stamp,
           completed_at_utc=datetime.now(timezone.utc).isoformat(),pagination_complete=True,
           requested_start_season=first,requested_end_season=last,assets=manifest,excluded_rows=excluded,
           games=sorted(games,key=lambda g:(g['date'],g['game_id']))))


def merge(older,newer,target):
    import pyarrow.parquet as pq
    if target.exists():
        raise FileExistsError(target)
    target.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        stage=Path(tmp)/'dataset'
        files=[]
        rows_by_year={}
        source_hashes={}
        observed={}
        for kind,meta_path,name_key in [('schedule','schedule/games.json','file'),('players','players/manifest.json','name'),
                                       ('context','context/manifest.json','file')]:
            documents=[]
            for src in (older,newer):
                content=(src/meta_path).read_bytes()
                doc=json.loads(content)
                documents.append(doc)
                source_hashes[f'{src.name}/{meta_path}']=digest(content)
                entries=doc['assets'] if kind=='schedule' else doc['files']
                for entry in entries:
                    if entry.get('state','verified')!='verified':
                        continue
                    name=entry[name_key]
                    if Path(name).name!=name:
                        raise ValueError('Invalid source filename')
                    path=Path('schedule/raw' if kind=='schedule' else kind)/name
                    raw=(src/path).read_bytes()
                    if digest(raw)!=entry['sha256']:
                        raise ValueError(f'{path}: SHA-256 mismatch')
                    save(stage/path,raw)
                    table=entry.get('table',kind)
                    year=entry['season']
                    year_counts=rows_by_year.setdefault(year,{})
                    if table in year_counts:
                        raise ValueError('Overlapping season table')
                    final_ids=observed.get(year,set())
                    if kind=='schedule':
                        n=entry['source_rows']
                    else:
                        pf=pq.ParquetFile(stage/path)
                        n=pf.metadata.num_rows
                        if 'rows' in entry and n!=entry['rows']:
                            raise ValueError('Unexpected Parquet row count')
                        if 'game_id' in pf.schema_arrow.names:
                            ids={str(v) for v in pf.read(columns=['game_id']).column('game_id').unique().to_pylist()}
                            year_counts[table+'_covered_final_games']=len(ids&final_ids)
                    year_counts[table]=n
                    files.append(dict(path=str(path),season=year,sha256=entry['sha256'],bytes=len(raw),rows=n,
                                      source_url=entry.get('url',ROOT+name)))
            left,right=documents
            if kind=='schedule':
                if not all(d.get('pagination_complete') is True and d.get('source')==SOURCE for d in documents):
                    raise ValueError('Complete independent schedules required')
                if left['requested_end_season']+1!=right['requested_start_season']:
                    raise ValueError('Consecutive, disjoint ranges required')
                games=sorted(validate_games(left['games']+right['games']),key=lambda g:(g['date'],g['game_id']))
                for g in games:
                    if g['status']=='final':
                        observed.setdefault(g['season'],set()).add(g['game_id'])
                merged=dict(right,games=games,assets=left['assets']+right['assets'],
                            excluded_rows=left['excluded_rows']+right['excluded_rows'],
                            requested_start_season=left['requested_start_season'],
                            acquired_at_utc=min(d['acquired_at_utc'] for d in documents),
                            completed_at_utc=max(d['completed_at_utc'] for d in documents))
            else:
                key=lambda e:(e['season'],e.get('table',''))
                entries=sorted(left['files']+right['files'],key=key)
                if len({key(e) for e in entries})!=len(entries):
                    raise ValueError('Manifests overlap')
                merged=dict(right,files=entries)
                if kind=='players':
                    merged['fetched_at']=max(d['fetched_at'] for d in documents)
            record(stage/meta_path,merged)
        for year,ids in observed.items():
            rows_by_year[year]['final_games']=len(ids)
            if not all(k in rows_by_year[year] for k in ('schedule','players','team_boxscores','pbp','game_rosters')):
                raise ValueError(f'Incomplete season {year}')
        record(stage/'inventory.json',dict(source='SportsDataverse / hoopR; upstream ESPN',license=LICENSE,
               parent_manifests=source_hashes,counts_by_end_year=rows_by_year,files=files))
        stage.rename(target)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='cmd',required=True)
    s=sub.add_parser('schedules')
    s.add_argument('out',type=Path)
    s.add_argument('--first',type=int,default=2015)
    s.add_argument('--last',type=int,default=2020)
    m=sub.add_parser('merge')
    for k in ('older','newer','out'):
        m.add_argument(k,type=Path)
    v=sub.add_parser('features')
    v.add_argument('root',type=Path)
    v.add_argument('out',type=Path)
    v.add_argument('--last-season',type=int,default=2026)
    a=p.parse_args()
    if a.cmd=='schedules':
        schedules(a.out,a.first,a.last)
    elif a.cmd=='merge':
        merge(a.older,a.newer,a.out)
    else:
        feature_view(a.root,a.out,a.last_season)
