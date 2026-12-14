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


def recorder_order(rows):
    """Sequence can break ties only within the same identified recorder and UTC hour."""
    series={(r.get('source_witness'),r['file'][:13]) for r in rows}
    seqs={r.get('sequence') for r in rows}
    if len(series)!=1 or None in seqs or len(seqs)!=len(rows) or next(iter(series))[0] is None:
        return None
    ordered=sorted(rows,key=lambda r:r['sequence'])
    if any(a['timestamp']>b['timestamp'] for a,b in zip(ordered,ordered[1:])):
        return None
    return ordered


def clock_issues(rows, token, last):
    reasons=set()
    for row in rows:
        if row['asset_id']!=token:
            reasons.add('unresolved_mirror')
        if row['event_type']=='tick_size_change':
            reasons.add('tick_size_change')
        lag=row['received']-row['timestamp']
        if lag<timedelta(0):
            reasons.add('negative_receive_lag')
        if lag>timedelta(seconds=5):
            reasons.add('receive_lag_over_five_seconds')
        if row['timestamp']<last:
            reasons.add('venue_timestamp_regression')
    return reasons


def serial_levels(levels):
    return {side:[[str(p),str(s)] for p,s in sorted(book.items())] for side,book in levels.items()}


def updates(events, token, anchor, optimize):
    """Yield receive-time groups and retain boundaries around exchange book snapshots."""
    for received, group in groupby(events,key=lambda r:r['received']):
        if received<anchor['received']:
            continue
        rows=[r for r in group if r['asset_id']==token or
              (r['mirror_dropped'] and r['event_type']!='best_bid_ask')]
        if not rows:
            continue
        if received==anchor['received']:
            if rows==[anchor]:
                continue
            ordered=recorder_order(rows) if optimize else None
            if not ordered or anchor not in ordered:
                yield received,[], 'same_millisecond_seed_order_unknown'
                continue
            rows=ordered[ordered.index(anchor)+1:]
        if not rows:
            continue
        has_snapshot=any(r['event_type']=='book' for r in rows)
        if optimize and has_snapshot and len(rows)>1:
            ordered=recorder_order(rows)
            if ordered is None:
                yield received,[], 'snapshot_and_delta_order_unknown'
                continue
            chunk=[]
            for row in ordered:
                if row['event_type']=='book':
                    if chunk:
                        yield received,chunk,None
                        chunk=[]
                    yield received,[row],None
                else:
                    chunk.append(row)
            if chunk:
                yield received,chunk,None
        else:
            yield received,rows,None


def replay(rows, token, seed, arrival, deadline, *, optimize=False):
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
    for received,relevant,ordering_issue in updates(events,token,anchor,optimize):
        if received>arrival and not arrival_sampled:
            arrival_sampled=True
            if levels and top(levels):
                exact=dict(as_of=arrival.isoformat(),top=list(map(str,top(levels))),updates=count)
        if ordering_issue:
            levels=None
            issues[ordering_issue]+=1
            continue
        reasons=clock_issues(relevant,token,last)
        if reasons:
            levels=None
            issues.update(sorted(reasons))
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
            ordered=recorder_order(changed)
            if ordered is None:
                levels=None
                issues['duplicate_price_level_order_unknown']+=1
                continue
            changed=ordered
        if any(r['side'] not in levels or r['price'] is None
                or not 0<r['price']<1 or r['size'] is None or r['size']<0 for r in changed):
            levels=None
            issues['invalid_price_change']+=1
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
            after=dict(top=list(map(str,current)),levels=serial_levels(levels),
                       updates=count, seed=active_seed, deltas=list(evidence),
                       agreement='Venue top fields agree with replayed prices',**ref(changed[-1]))
    return dict(status='checked_arrival_delta' if after else 'unrecovered',as_of_arrival=exact or None,
                post_arrival=after,issues=dict(issues),snapshot_controls=confirmations,
                terminal_levels=serial_levels(levels) if levels else None, terminal_updates=count)


def blind_check(rows, seed, reference, *, optimize):
    """Compare with one withheld native snapshot, without using it as an anchor."""
    token=int(reference['token']).to_bytes(32,'big')
    target=next((r for r in rows if not r.get('mirrored') and r['file']==reference['file']
                 and r['row_ordinal']==reference['ordinal'] and r['asset_id']==token
                 and r['event_type']=='book'),None)
    if target is None:
        return dict(status='reference_not_loaded')
    before=[r for r in rows if r['received']<target['received']]
    same_time=[r for r in rows if r['received']==target['received'] and
               (r['asset_id']==token or r['mirror_dropped'])]
    if len(same_time)>1:
        ordered=recorder_order(same_time) if optimize else None
        if ordered is None or target not in ordered:
            return dict(status='reference_tie_order_unknown',reference=ref(target))
        before.extend(ordered[:ordered.index(target)])
    if any(r['asset_id']==token and r['timestamp']>target['timestamp'] for r in before):
        return dict(status='reference_regresses_venue_time',reference=ref(target))
    inspected=replay(before,token,seed,target['received'],target['received'],optimize=optimize)
    predicted=inspected.get('terminal_levels')
    if predicted is None:
        return dict(status='unreconstructable',reference=ref(target),issues=inspected.get('issues',{}))
    observed=snapshot(target)
    if observed is None:
        return dict(status='reference_invalid',reference=ref(target))
    from decimal import Decimal

    proposed={side:{Decimal(p):Decimal(s) for p,s in book} for side,book in predicted.items()}
    actual=top(observed)
    estimate=top(proposed)
    best_sizes_match=(actual==estimate and all(proposed[side][p]==observed[side][p]
                                              for side,p in zip(('BUY','SELL'),actual)))
    differing=sum(proposed[side].get(px)!=observed[side].get(px)
                  for side in observed for px in proposed[side].keys()|observed[side].keys())
    return dict(status='depth_exact' if not differing else 'depth_mismatch',
                reference=ref(target),same_top=actual==estimate,same_top_sizes=best_sizes_match,
                differing_levels=differing,updates=inspected['terminal_updates'])


def run(args):
    coverage, boundaries = read(args.coverage),read(args.boundaries)
    candidates=[(g,p) for g in coverage['rows'] for p in g['periods']
                if p['period']==2 and p['signal_books'] and not p['arrival_books_same_side']]
    if len(candidates)!=30:
        raise ValueError('Original thirty game gap population changed')
    controls=[(g,p) for g in coverage['rows'] for p in g['periods']
              if p['period']==2 and p['signal_books'] and p['arrival_books_same_side']]
    if args.blind_controls and len(controls)!=51:
        raise ValueError('Original 51-game control population changed')
    seed_points={g['game_id']:next(q for q in g['checkpoints'] if q['period']==2)
                 for g in boundaries['rows'] if 'checkpoints' in g}
    assets,_=contracts(args.archive,args.predictions)
    market={v['game_id']:v for v in assets.values()}
    tokens=defaultdict(set)
    for token,item in assets.items():
        tokens[item['game_id']].add(token)
    windows=defaultdict(dict)
    case_rows=[]
    for game,period in candidates+(controls if args.blind_controls else []):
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
    controls_audit=[]
    for gid,period,arrival,deadline in case_rows:
        if period['arrival_books_same_side']:
            reference=min(period['arrival_books_same_side'],key=lambda r:(r['at'],r['source_at'],r['file'],r['ordinal']))
            seed,=[r for r in period['signal_books'] if r['token']==reference['token']]
            controls_audit.append(dict(game_id=gid,
                                      baseline=blind_check(rows[gid],seed,reference,optimize=False),
                                      optimized=blind_check(rows[gid],seed,reference,optimize=True)))
            continue
        output={row['token']:replay(rows[gid],int(row['token']).to_bytes(32,'big'),row,arrival,deadline,
                                    optimize=True)
                for row in period['signal_books']}
        audit.append(dict(game_id=gid,simulated_arrival_at=arrival.isoformat(),deadline_at=deadline.isoformat(),
                          tokens=output,recovered=any(r['post_arrival'] for r in output.values() if 'post_arrival' in r)))
    recovered=sum(a['recovered'] for a in audit)
    control_counts={mode:dict(Counter(row[mode]['status'] for row in controls_audit))
                    for mode in ('baseline','optimized')}
    errors=Counter(reason for g in audit if not g['recovered']
                   for reason in {k for token in g['tokens'].values() for k in token.get('issues',{})})
    record(args.out,dict(input_coverage_sha256=digest(args.coverage.read_bytes()),games=len(audit),
                         checked_arrival_delta_games=recovered,unrecovered_games=len(audit)-recovered,
                         unrecovered_issue_game_counts=dict(errors),blind_control_counts=control_counts,
                         blind_controls=controls_audit,sources=source,rows=audit,
                         orders_submitted=0,trading_metrics=None))
    print(f'{recovered}/{len(audit)} recovery candidates; blind controls {control_counts}; gaps {dict(errors)}')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--with-provenance',action='store_true')
    parser.add_argument('--fetch-provenance',action='store_true',help='One-shot read for missing provenance files')
    parser.add_argument('--blind-controls',action='store_true')
    for name in ('coverage','boundaries','archive','predictions','books','out'):
        parser.add_argument(name,type=Path)
    run(parser.parse_args())
