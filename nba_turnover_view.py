"""Build a comparable, lagged player-turnover proxy across changing ESPN team schemas."""
import argparse
import json
import os
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from study_sources import digest, record


def player_totals(table):
    by_team=defaultdict(dict)
    for r in table.to_pylist():
        if r['athlete_id'] is None:
            if any(r[k] for k in ('minutes','points','turnovers')):
                raise ValueError('Unidentified player with recorded statistics')
            continue
        key=(r['game_id'],r['team_id'])
        line=(r['minutes'],r['points'],r['turnovers'])
        roster=by_team[key]
        if r['athlete_id'] in roster and roster[r['athlete_id']]!=line:
            raise ValueError(f'Conflicting player statistics in {key}')
        roster[r['athlete_id']]=line
    totals={}
    for key,roster in by_team.items():
        active=[r for r in roster.values() if any(v is not None for v in r)]
        if len(active)<5 or any(t is None or p is None or min(t,p)<0 for _,p,t in active):
            continue
        totals[key]=(sum(p for _,p,_ in active),sum(t for _,_,t in active))
    return totals


def derive(source, target):
    if target.exists():
        raise FileExistsError(target)
    target.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        stage=Path(tmp)/'view'
        for sub in ('schedule','players'):
            for p in (source/sub).rglob('*'):
                dest=stage/p.relative_to(source)
                if p.is_file():
                    dest.parent.mkdir(parents=True,exist_ok=True)
                    os.link(p,dest)
        ctx=json.loads((source/'context/manifest.json').read_bytes())
        ctx['files']=[f for f in ctx['files'] if f['table']=='team_boxscores']
        players=json.loads((source/'players/manifest.json').read_bytes())
        player_assets={f['season']:f for f in players['files']}
        (stage/'context').mkdir()
        audit={}
        for asset in ctx['files']:
            year=asset['season']
            pa_asset=player_assets[year]
            p=source/'players'/pa_asset['name']
            b=source/'context'/asset['file']
            if digest(p.read_bytes())!=pa_asset['sha256'] or digest(b.read_bytes())!=asset['sha256']:
                raise ValueError('Source hash mismatch')
            fields=['game_id','team_id','athlete_id','minutes','points','turnovers']
            totals=player_totals(pq.read_table(p,columns=fields))
            table=pq.read_table(b)
            revised=[]
            stats=Counter()
            for row in table.select(['game_id','team_id','team_score','total_turnovers']).to_pylist():
                entry=totals.get((row['game_id'],row['team_id']))
                value=entry[1] if entry and entry[0]==row['team_score'] else None
                revised.append(value)
                stats['team_rows']+=1
                stats['source_total_missing']+=int(row['total_turnovers'] is None)
                stats['player_sum_available']+=int(value is not None)
                stats['recovered_previously_missing']+=int(value is not None and row['total_turnovers'] is None)
            idx=table.schema.get_field_index('total_turnovers')
            field=table.schema.field(idx)
            changed=table.set_column(idx,field,pa.array(revised,type=field.type))
            dst=stage/'context'/asset['file']
            pq.write_table(changed,dst,compression='zstd')
            audit[year]=dict(**stats,original_sha256=asset['sha256'],derived_sha256=digest(dst.read_bytes()))
            asset.update(sha256=audit[year]['derived_sha256'],bytes=dst.stat().st_size)
        record(stage/'context/manifest.json',ctx)
        parent=source/'derivation.json'
        record(stage/'derivation.json',dict(definition='The team-box total_turnovers slot in this derived view contains only the sum of recorded individual player turnovers. Team-only turnovers are excluded. Require complete active rows and point totals matching the team box.',years=audit,
               parent_view_sha256=digest(parent.read_bytes()) if parent.exists() else None,
               code_sha256=digest(Path(__file__).read_bytes())))
        stage.rename(target)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('target',type=Path)
    args=parser.parse_args()
    derive(args.source,args.target)
