"""Audit Q2 archive gaps by replaying native market book deltas, without trading."""
import argparse
import hashlib
import json
from collections import Counter, defaultdict
from datetime import timedelta
from itertools import groupby
from pathlib import Path

from nba_games import parse_time
from nba_paper import contracts
from study_sources import digest, record

FIELDS = ['asset_id','market','timestamp','recv_lag_ms','row_ordinal','event_type','mirror_dropped',
          'bids','asks','price','size','side','best_bid','best_ask']
KINDS = ['book','price_change','best_bid_ask','tick_size_change']


def read(path):
    return json.loads(path.read_bytes())


def ref(row):
    return dict(file=row['file'],ordinal=row['row_ordinal'],received_at=row['received'].isoformat(),
                source_at=row['timestamp'].isoformat(),mirrored=row.get('mirrored',False))


def mirror(row, token, provenance):
    shift=provenance['twin_recv_delta_ns']
    sequence=provenance['twin_seq_delta']
    if shift is None or sequence is None:
        return None
    complement=lambda value: 1-value if value is not None else None
    def levels(values):
        return [{'price':complement(x['price']),'size':x['size']} for x in values or []]
    return dict(row,asset_id=token,mirrored=True,mirror_dropped=False,
                received=row['received']+timedelta(microseconds=shift//1000),
                sequence=row['sequence']+sequence,source_witness=None,
                price=complement(row['price']),side={'BUY':'SELL','SELL':'BUY'}.get(row['side']),
                best_bid=complement(row['best_ask']),best_ask=complement(row['best_bid']),
                bids=levels(row['asks']),asks=levels(row['bids']))


def scan(cache, receipt, windows, use_provenance, fetch_provenance):
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    rows = defaultdict(list)
    source = []
    for hour in receipt['hours']:
        scoped = windows.get(hour['hour'],{})
        if not scoped:
            continue
        if hour['gaps'] or not hour['evidence']:
            raise ValueError(f'Incomplete source hour {hour["hour"]}')
        for item in hour['evidence']:
            path = cache/item['name']
            with path.open('rb') as stream:
                if hashlib.file_digest(stream,'sha256').hexdigest()!=item['sha256']:
                    raise ValueError('Raw market archive changed')
            source.append(item)
            keys = pa.array(list(scoped),type=pa.binary())
            types = pa.array(KINDS,type=pa.string())
            selected=[]
            for batch in pq.ParquetFile(path).iter_batches(columns=FIELDS,batch_size=32000):
                keep = pc.and_(pc.is_in(batch.column('market').cast(pa.binary()),value_set=keys),
                               pc.is_in(batch.column('event_type').cast(pa.string()),value_set=types))
                for event in batch.filter(keep).to_pylist():
                    gid, start, end, tokens = scoped[event['market']]
                    received = event['timestamp']+timedelta(milliseconds=event['recv_lag_ms'])
                    pad=timedelta(seconds=5) if use_provenance else timedelta(0)
                    if start-pad<=received<=end+pad and received.strftime('%Y-%m-%dT%H')==hour['hour']:
                        selected.append((dict(event,received=received,file=path.name),gid,start,end,tokens))
            provenance={}
            if use_provenance and selected:
                name=path.name.removesuffix('.parquet')+'.provenance.parquet'
                listing=read(cache/f"{hour['hour']}.manifest.json")['files']
                info,=[r for r in listing if r['file']==name]
                side=cache/name
                url=item['url'].rsplit('/',1)[0]+'/'+name
                if fetch_provenance and not side.exists():
                    from nba_expand_history_sources import get

                    get(side,url,400_000_000)
                with side.open('rb') as stream:
                    if hashlib.file_digest(stream,'sha256').hexdigest()!=info['sha256']:
                        raise ValueError('Provenance checksum mismatch')
                source.append(dict(name=name,sha256=info['sha256'],url=url))
                ordinals=pa.array(sorted({e['row_ordinal'] for e,*_ in selected}),type=pa.int64())
                cols=['row_ordinal','sequence','source_witness','twin_seq_delta','twin_recv_delta_ns']
                for batch in pq.ParquetFile(side).iter_batches(columns=cols,batch_size=64000):
                    for r in batch.filter(pc.is_in(batch.column('row_ordinal'),value_set=ordinals)).to_pylist():
                        provenance[r['row_ordinal']]=r
            for event,gid,start,end,tokens in selected:
                if use_provenance:
                    p=provenance[event['row_ordinal']]
                    event.update(sequence=p['sequence'],source_witness=p['source_witness'])
                    if event['mirror_dropped'] and event['asset_id'] in tokens:
                        other,=tokens-{event['asset_id']}
                        twin=mirror(event,other,p)
                        if twin is not None:
                            event['mirror_dropped']=False
                            if start<=twin['received']<=end:
                                rows[gid].append(twin)
                if start<=event['received']<=end:
                    rows[gid].append(event)
    seen = {row['hour'] for row in receipt['hours']}
    if set(windows)-seen:
        raise ValueError('A required archive hour is absent')
    return rows,source


def top(levels):
    bids,asks = levels['BUY'],levels['SELL']
    return (max(bids),min(asks)) if bids and asks else None


def snapshot(event):
    levels = {side:{r['price']:r['size'] for r in event[name] or []}
              for side,name in (('BUY','bids'),('SELL','asks'))}
    price = top(levels)
    return levels if price and 0<price[0]<price[1]<1 else None


def replay(rows, token, seed, arrival, deadline):
    events = sorted(rows,key=lambda r:(r['received'],r['timestamp'],r['file'],r['row_ordinal']))
    anchor = next((r for r in events if r['file']==seed['file'] and r['row_ordinal']==seed['ordinal']
                   and not r.get('mirrored')),None)
    if not anchor or anchor['asset_id']!=token or anchor['event_type']!='book':
        return dict(status='missing_verified_seed')
    levels = snapshot(anchor)
    if not levels:
        return dict(status='invalid_seed')
    count = 0
    issues = Counter()
    exact = None
    arrival_sampled = False
    after = None
    last = anchor['timestamp']
    evidence = []
    confirmations = []
    active_seed=seed
    for received, group in groupby(events,key=lambda r:r['received']):
        if received<anchor['received']:
            continue
        if received>arrival and not arrival_sampled:
            arrival_sampled=True
            if levels and top(levels):
                exact=dict(as_of=arrival.isoformat(),top=list(map(str,top(levels))),updates=count)
        relevant = [r for r in group if r is not anchor and
                    (r['asset_id']==token or (r['mirror_dropped'] and r['event_type']!='best_bid_ask'))]
        if not relevant:
            continue
        if received==anchor['received'] or any(r['asset_id']!=token or r['event_type']=='tick_size_change'
               or not timedelta(0)<=r['received']-r['timestamp']<=timedelta(seconds=5)
               or r['timestamp']<last for r in relevant):
            levels=None
            issues['unverifiable_mirror_tick_or_clock']+=1
            continue
        changed = [r for r in relevant if r['event_type']=='price_change']
        books = [r for r in relevant if r['event_type']=='book']
        checks = {tuple((r['best_bid'],r['best_ask'])) for r in relevant if r['best_bid'] is not None
                  and r['best_ask'] is not None}
        last = max(r['timestamp'] for r in relevant)
        if books:
            if len(books)!=1 or changed:
                levels=None
                issues['ambiguous_snapshot_order']+=1
                continue
            observed=snapshot(books[0])
            if levels and count and observed:
                confirmations.append(dict(match=observed==levels,**ref(books[0])))
            levels=observed
            active_seed=ref(books[0])
            evidence=[]
            count=0
            continue
        if levels is None:
            continue
        keys={(r['side'],r['price']) for r in changed}
        if len(keys)!=len(changed):
            seqs={r.get('sequence') for r in changed}
            witnesses={r.get('source_witness') for r in changed}
            if None in seqs or len(seqs)!=len(changed) or None in witnesses or len(witnesses)!=1:
                levels=None
                issues['ambiguous_or_invalid_level']+=1
                continue
            changed.sort(key=lambda r:r['sequence'])
        if any(r['side'] not in levels or r['price'] is None
                or not 0<r['price']<1 or r['size'] is None or r['size']<0 for r in changed):
            levels=None
            issues['ambiguous_or_invalid_level']+=1
            continue
        for event in changed:
            side,price,size=event['side'],event['price'],event['size']
            if size:
                levels[side][price]=size
            else:
                levels[side].pop(price,None)
        current=top(levels)
        if not current or current[0]>=current[1] or (checks and current not in checks):
            levels=None
            issues['top_of_book_disagrees']+=1
            continue
        count+=len(changed)
        evidence.extend(ref(r) for r in changed)
        if (after is None and changed and checks=={current} and arrival<=received<=deadline
                and min(r['timestamp'] for r in changed)>=arrival):
            after=dict(top=list(map(str,current)),levels={side:[[str(p),str(s)] for p,s in sorted(book.items())]
                        for side,book in levels.items()}, updates=count, seed=active_seed, deltas=list(evidence),
                       agreement='Venue top fields agree with replayed prices',**ref(changed[-1]))
    return dict(status='checked_arrival_delta' if after else 'unrecovered',as_of_arrival=exact or None,
                post_arrival=after,issues=dict(issues),snapshot_controls=confirmations)


def run(args):
    coverage, boundaries = read(args.coverage),read(args.boundaries)
    candidates=[(g,p) for g in coverage['rows'] for p in g['periods']
                if p['period']==2 and p['signal_books'] and not p['arrival_books_same_side']]
    if len(candidates)!=30:
        raise ValueError('Original thirty game gap population changed')
    seed_points={g['game_id']:next(q for q in g['checkpoints'] if q['period']==2)
                 for g in boundaries['rows'] if 'checkpoints' in g}
    assets,_=contracts(args.archive,args.predictions)
    market={v['game_id']:v for v in assets.values()}
    tokens=defaultdict(set)
    for token,item in assets.items():
        tokens[item['game_id']].add(token)
    windows=defaultdict(dict)
    case_rows=[]
    for game,period in candidates:
        gid=game['game_id']
        at=parse_time(period['decision_at'])
        arrival=at+timedelta(seconds=1)
        deadline=min(arrival+timedelta(seconds=12),parse_time(seed_points[gid]['next_period_source_at'])
                     -timedelta(milliseconds=1),parse_time(market[gid]['settled_at'])-timedelta(milliseconds=1))
        start=min(parse_time(r['at']) for r in period['signal_books'])
        end=deadline
        pad=timedelta(seconds=5) if args.with_provenance else timedelta(0)
        for hour in {t.strftime('%Y-%m-%dT%H') for t in (start-pad,end+pad)}:
            windows[hour][bytes.fromhex(market[gid]['market'][2:])]=gid,start,end,tokens[gid]
        case_rows.append((gid,period,arrival,deadline))
    receipt=read(args.books/'receipt.json')
    rows,source=scan(args.books/'cache',receipt,windows,args.with_provenance,args.fetch_provenance)
    audit=[]
    for gid,period,arrival,deadline in case_rows:
        output={row['token']:replay(rows[gid],int(row['token']).to_bytes(32,'big'),row,arrival,deadline)
                for row in period['signal_books']}
        audit.append(dict(game_id=gid,simulated_arrival_at=arrival.isoformat(),deadline_at=deadline.isoformat(),
                          tokens=output,recovered=any(r['post_arrival'] for r in output.values() if 'post_arrival' in r)))
    recovered=sum(a['recovered'] for a in audit)
    record(args.out,dict(input_coverage_sha256=digest(args.coverage.read_bytes()),games=len(audit),
                         checked_arrival_delta_games=recovered,unrecovered_games=len(audit)-recovered,
                         sources=source,rows=audit,orders_submitted=0,trading_metrics=None))
    print(f'{recovered}/{len(audit)} recovery candidates')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--with-provenance',action='store_true')
    parser.add_argument('--fetch-provenance',action='store_true',help='One-shot read for missing provenance files')
    for name in ('coverage','boundaries','archive','predictions','books','out'):
        parser.add_argument(name,type=Path)
    run(parser.parse_args())
