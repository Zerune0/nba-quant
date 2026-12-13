"""One-off extraction of timestamped native books around NBA period boundaries."""
import argparse
import hashlib
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path
from urllib.error import URLError

from nba_expand_history_sources import get
from nba_games import parse_time
from nba_paper import contracts, eligible_levels
from study_sources import record

ROOT = 'https://dl.pendulumflow.com/v3.1'
COLUMNS = ['asset_id', 'market', 'timestamp', 'recv_lag_ms', 'event_type', 'row_ordinal', 'bids', 'asks']


def scan(file, spec, assets, ranges):
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    with file.open('rb') as handle:
        if hashlib.file_digest(handle, 'sha256').hexdigest() != spec['sha256'] or file.stat().st_size != spec['size']:
            raise ValueError('Book checksum mismatch')
    tokens = [key for key, val in assets.items() if val['game_id'] in ranges]
    rows = []
    for batch in pq.ParquetFile(file).iter_batches(columns=COLUMNS, batch_size=32000):
        mask = pc.and_(pc.equal(batch.column('event_type').cast(pa.string()), 'book'),
                      pc.is_in(batch.column('asset_id').cast(pa.binary()), value_set=pa.array(tokens, type=pa.binary())))
        for row in batch.filter(mask).to_pylist():
            item = assets[row['asset_id']]
            lag = row['recv_lag_ms']
            if lag is None or not 0 <= lag <= 5000 or row['market'] != bytes.fromhex(item['market'][2:]):
                continue
            received = row['timestamp'] + timedelta(milliseconds=lag)
            if received.strftime('%Y-%m-%dT%H') != file.name[:13]:
                continue
            windows = [(q, lo, hi) for q, lo, hi in ranges[item['game_id']] if lo <= received <= hi]
            if not windows:
                continue
            bids, asks = eligible_levels(row['bids']), eligible_levels(row['asks'])
            valid = bool(bids and asks and bids[-1][0] < asks[0][0])
            for period, _, _ in windows:
                rows.append(dict(game_id=item['game_id'], period=period, token=item['token'],
                                 at=received.isoformat(), source_at=row['timestamp'].isoformat(),
                                 file=file.name, ordinal=row['row_ordinal'], valid=valid, bids=bids, asks=asks))
    return rows


def extract(boundaries, archive, predictions, out, fetch):
    assets, contract_gaps = contracts(archive, predictions)
    settled = {k: v for k, v in assets.items() if v['settled_at']}
    gids = {v['game_id'] for v in settled.values()}
    windows = defaultdict(lambda: defaultdict(list))
    doc = json.loads(boundaries.read_bytes())
    for row in doc['rows']:
        gid = row['game_id']
        if gid not in gids:
            continue
        for q in row.get('checkpoints', []):
            t = parse_time(q['source_at'])
            lo, hi = t-timedelta(seconds=15), t+timedelta(seconds=33)
            if hi >= parse_time(q['next_period_source_at']):
                hi = parse_time(q['next_period_source_at'])-timedelta(milliseconds=1)
            for hour in {lo.strftime('%Y-%m-%dT%H'), hi.strftime('%Y-%m-%dT%H')}:
                windows[hour][gid].append((q['period'], lo, hi))

    def one(item):
        hour, ranges = item
        output = out/'hours'/f'{hour}.json'
        if output.exists():
            return json.loads(output.read_bytes())['summary']
        prefix = f"{ROOT}/{hour[:10]}/{hour[11:]}/"
        original = archive/'market-books'
        candidates = [original, out/'cache']
        rows, gaps, evidence = [], [], []
        try:
            filename = f'{hour}.manifest.json'
            manifest = next((p/filename for p in candidates if (p/filename).exists()), out/'cache'/filename)
            if not manifest.exists() and not fetch:
                raise ValueError('missing_hour_manifest')
            listing = json.loads(get(manifest, prefix+filename, 8_000_000).decode())['files']
            sports = [f for f in listing if f['role']=='lean' and f['category']=='sports']
            selected = [f for f in sports if f['sub_tag']=='nba'] or [f for f in sports if f['sub_tag'] is None]
            if not selected:
                raise ValueError('no_nba_or_combined_sports_shard')
            for shard in selected:
                name = shard['file']
                if Path(name).name != name:
                    raise ValueError('Unexpected archive filename')
                path = next((p/name for p in candidates if (p/name).exists()), out/'cache'/name)
                if not path.exists():
                    if not fetch:
                        raise ValueError('missing_hour_shard')
                    get(path, prefix+name, 400_000_000)
                rows.extend(scan(path, shard, settled, ranges))
                evidence.append(dict(name=name, sha256=shard['sha256'], url=prefix+name))
        except (OSError, URLError, ValueError, KeyError) as exc:
            gaps.append(str(exc))
        summary = dict(hour=hour, games=sorted(ranges), snapshots=len(rows), gaps=gaps, evidence=evidence)
        # Preserve cached source files; failed reads may be retried on a new output path.
        record(output, dict(summary=summary, rows=rows))
        return summary

    with ThreadPoolExecutor(max_workers=4) as pool:
        hours = []
        for row in pool.map(one, sorted(windows.items())):
            hours.append(row)
            print(row['hour'], row['snapshots'], row['gaps'], flush=True)
    record(out/'receipt.json', dict(candidate_games=doc['candidates'], resolved_games=len(gids),
                                   contract_gaps=contract_gaps, hours=hours))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('boundaries', 'archive', 'predictions', 'out'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--fetch-once', action='store_true')
    args = parser.parse_args()
    extract(args.boundaries, args.archive, args.predictions, args.out, args.fetch_once)
