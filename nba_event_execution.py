"""Replay one real NBA checkpoint into an auditable local IOC and settlement ledger."""
import argparse
import hashlib
import json
import sqlite3
from datetime import timedelta
from decimal import Decimal
from pathlib import Path

from nba_games import parse_time
from nba_identity import team_code
from nba_live_events import normalize
from nba_event_predict import predict
from nba_result_snapshot import finals
from study_sources import digest, record

D=Decimal


def observation(path, game_id, family):
    from scipy.special import logit

    raw=(path/'source.json').read_bytes()
    receipt=json.loads((path/'receipt.json').read_bytes())
    row=json.loads((path/'observation.json').read_bytes())
    if (receipt['game_id']!=game_id or receipt['source_sha256']!=digest(raw)
            or receipt['received_at']!=row['received_at'] or not row['prospective']):
        raise ValueError('Live source could not be verified')
    _,start,teams,states,_,_=normalize(raw,game_id)
    event=json.loads(raw)['plays'][-1]
    state=states[-1]
    if (state['period']!=row['period'] or state['seconds_left']!=row['seconds_left']
            or list(state['score'])!=row['score']):
        raise ValueError('Live state differs from saved observation')
    model=Path(__file__).resolve().parent/'experiments/in-game-v1'/f'game-{family}-model.json'
    encoded=model.read_bytes()
    forecast=row['predictions']['game'][family]
    if (digest(encoded)!=receipt['model_sha256'][model.name] or any(
            abs(forecast[k]-v)>1e-12 for k,v in
            predict(json.loads(encoded),state,float(logit(receipt['pregame_home'])),False).items())):
        raise ValueError('Saved full-game forecast differs from the pinned model')
    return dict(at=row['received_at'],period=row['period'],seconds=row['seconds_left'],
                score=row['score'],event=str(event['id']),clock=event['clock']['displayValue'],
                source_event_time=event.get('wallclock'),source_sha256=digest(raw),
                observation_sha256=digest((path/'observation.json').read_bytes()),
                p_home=str(row['predictions']['game'][family]['home']),start=start.isoformat(),
                teams={side:team_code(name) for side,name in teams.items()})


def contract(archive, final_receipt, state, gid):
    event=json.loads((archive/'market.json').read_bytes())
    market,=[m for m in event['markets'] if m['slug']==event['slug'] and m['sportsMarketType']=='moneyline']
    payouts=list(map(D,json.loads(market['outcomePrices'])))
    teams=list(map(team_code,json.loads(market['outcomes'])))
    tokens=json.loads(market['clobTokenIds'])
    games=finals(final_receipt)['games']
    game,=[g for g in games if g['game_id']==gid]
    winner=game['home'] if game['home_score']>game['away_score'] else game['away']
    closed=parse_time(market['closedTime'])
    if (len(set(tokens))!=2 or set(teams)!=set(state['teams'].values())
            or parse_time(market['gameStartTime'])!=parse_time(state['start'])
            or {s:game[s] for s in ('home','away')}!=state['teams']
            or not market['closed'] or sorted(payouts)!=[D(0),D(1)] or teams[payouts.index(D(1))]!=winner
            or closed<=parse_time(state['at'])):
        raise ValueError('Market and independent scoreboard do not reconcile')
    home=teams.index(game['home'])
    return dict(id=market['conditionId'],tokens=dict(home=tokens[home],away=tokens[1-home]),
                payout=dict(zip(tokens,map(str,payouts),strict=True)),closed=closed.isoformat(),
                independent_final=[game['home_score'],game['away_score']],rules=market['description'],
                market_metadata_sha256=digest((archive/'market.json').read_bytes()),
                result_receipt_sha256=digest(final_receipt.read_bytes()),archived_fee_schedule=market.get('feeSchedule'))


def verified_books(archive, market):
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    tokens={int(x).to_bytes(32,'big'):x for x in market['tokens'].values()}
    condition=bytes.fromhex(market['id'][2:])
    books={token:[] for token in tokens.values()}
    evidence={}
    for file in sorted(archive.glob('*.parquet')):
        hour=file.name[11:13]
        listing=json.loads((archive/f'{hour}.manifest.json').read_bytes())['files']
        item,=[row for row in listing if row['file']==file.name]
        with file.open('rb') as handle:
            sha=hashlib.file_digest(handle,'sha256').hexdigest()
        if sha!=item['sha256'] or file.stat().st_size!=item['size']:
            raise ValueError('Book archive checksum mismatch')
        evidence[file.name]=sha
        fields=['event_type','timestamp','recv_lag_ms','market','asset_id','bids','asks','row_ordinal']
        for batch in pq.ParquetFile(file).iter_batches(columns=fields,batch_size=16000):
            mask=pc.and_(pc.equal(batch.column('event_type').cast(pa.string()),'book'),
                        pc.is_in(batch.column('asset_id').cast(pa.binary()),value_set=pa.array(list(tokens))))
            for row in batch.filter(mask).to_pylist():
                lag=row['recv_lag_ms']
                if row['market']!=condition or lag is None or not 0<=lag<=5000:
                    continue
                stamp=row['timestamp']+timedelta(milliseconds=lag)
                bids,asks=(sorted((D(str(x['price'])),D(str(x['size']))) for x in row[name] or [])
                           for name in ('bids','asks'))
                if (not bids or not asks or bids[-1][0]>=asks[0][0] or any(
                        not (px.is_finite() and qty.is_finite() and 0<px<1 and qty>0)
                        for px,qty in bids+asks)):
                    continue
                books[tokens[row['asset_id']]].append(dict(received=stamp,event=row['timestamp'],
                    bid=bids[-1][0],asks=asks,file=file.name,ordinal=row['row_ordinal']))
    for sequence in books.values():
        sequence.sort(key=lambda b:(b['received'],b['event'],b['file'],b['ordinal']))
    return books,evidence


def quote_ref(book):
    return dict(received=book['received'].isoformat(),event=book['event'].isoformat(),
                best_bid=str(book['bid']),best_ask=str(book['asks'][0][0]),file=book['file'],ordinal=book['ordinal'])


def unit_fee(px,rate):
    return rate*px*(1-px)


def decision(event, market, books, spec, probe_side=None):
    decision_at=parse_time(event['at'])
    arrival=decision_at+timedelta(seconds=spec['execution_delay_seconds'])
    stale=timedelta(seconds=spec['book_max_age_seconds'])
    wait=timedelta(seconds=spec['execution_snapshot_wait_seconds'])
    edge=D(spec['minimum_net_edge'])
    rate=D(spec['fee_rate_scenario'])
    p=D(event['p_home'])
    candidates=[]
    for side,token in market['tokens'].items():
        if probe_side is not None and side!=probe_side:
            continue
        available=[b for b in books.get(token,[]) if decision_at-stale<=b['received']<=decision_at]
        if available and decision_at-available[-1]['event']<=stale:
            quote=available[-1]
            px=quote['asks'][0][0]
            probability=p if side=='home' else 1-p
            candidates.append((probability-px-unit_fee(px,rate),token,probability,quote))
    result=dict(event=event,simulated_signal_at=decision_at.isoformat(),simulated_arrival_at=arrival.isoformat())
    if not candidates:
        return dict(result,status='no_trade',reason='no_fresh_decision_book')
    net,token,p,signal=max(candidates,key=lambda x:(x[0],x[1]))
    result.update(token=token,probability=str(p),signal_net_edge=str(net),signal_book=quote_ref(signal))
    if probe_side is None and net<edge:
        return dict(result,status='no_trade',reason='edge_below_threshold')
    execution=next((b for b in books[token] if arrival<=b['received']<=arrival+wait and
                    arrival<=b['event'] and b['received']<parse_time(market['closed'])),None)
    if execution is None:
        return dict(result,status='no_trade',reason='no_execution_book_in_window')
    budget=D(spec['max_cash_per_signal'])
    total=shares=fees=D(0)
    fills=[]
    best=execution['asks'][0][0]
    signal_ask=signal['asks'][0][0]
    midpoint=(signal_ask+signal['bid'])/2
    for px,depth in execution['asks']:
        fee=unit_fee(px,rate)
        if (p-px-fee<edge if probe_side is None else px+fee>D(spec['probe_max_unit_cost'])):
            break
        qty=min(depth,((budget-total)/(px+fee)).quantize(D('.00000001'),rounding='ROUND_DOWN'))
        if qty<=0:
            break
        total+=qty*(px+fee)
        shares+=qty
        fees+=qty*fee
        fills.append(dict(px=str(px),available=str(depth),shares=str(qty),fee=str(qty*fee)))
    result.update(execution_book=quote_ref(execution),execution_top_net_edge=str(p-best-unit_fee(best,rate)))
    if not fills:
        return dict(result,status='no_trade',reason='edge_disappeared_at_execution')
    return dict(result,status='filled',token=token,shares=str(shares),cash_cost=str(total),
                fee=str(fees),fills=fills,cash_unspent=str(budget-total),
                execution_status='partial_or_lot_residual' if budget-total>D('.000001') else 'budget_filled',
                attribution=dict(spread=str(shares*(signal_ask-midpoint)),delay=str(shares*(best-signal_ask)),
                                 depth=str(sum(D(f['shares'])*(D(f['px'])-best) for f in fills)),fee=str(fees)))


def append(db_path, contract_hash, key, entry):
    with sqlite3.connect(db_path) as db:
        db.execute('CREATE TABLE IF NOT EXISTS journal (key TEXT PRIMARY KEY, payload TEXT NOT NULL)')
        manifest=json.dumps({'contract_sha256':contract_hash})
        db.execute('INSERT OR IGNORE INTO journal VALUES (?,?)',('manifest',manifest))
        if db.execute('SELECT payload FROM journal WHERE key=?',('manifest',)).fetchone()[0]!=manifest:
            raise ValueError('Ledger belongs to different validated inputs')
        payload=json.dumps(entry,sort_keys=True)
        cursor=db.execute('INSERT OR IGNORE INTO journal VALUES (?,?)',(key,payload))
        if db.execute('SELECT payload FROM journal WHERE key=?',(key,)).fetchone()[0]!=payload:
            raise ValueError('Repeated journal key has different content')
        return cursor.rowcount==1


def run(archive, capture, spec_path, out, ledger=None):
    spec=json.loads(spec_path.read_bytes())
    gid=spec['game_id']
    saved=json.loads((capture/'settlement.json').read_bytes())
    boundaries={r['period']:r['received_at'] for r in saved['advanced_boundary_rows']}
    paths={p.parent.name:p.parent for p in (capture/'polls').glob('*/observation.json')}
    def get(at):
        return observation(paths[parse_time(at).strftime('%Y%m%dT%H%M%S%fZ')],gid,spec['forecast_family'])
    primary=get(boundaries[spec['period']])
    control=get(boundaries[spec['control_period']])
    previous=next(observation(folder,gid,spec['forecast_family']) for _,folder in sorted(paths.items(),reverse=True)
                  if (lambda r:r['prospective'] and r['period']==spec['period'] and r['seconds_left']>0
                      and parse_time(r['received_at'])<parse_time(primary['at']))(
                          json.loads((folder/'observation.json').read_bytes())))
    market=contract(archive,capture/'independent-final/receipt.json',primary,gid)
    books,files=verified_books(archive,market)
    main=decision(primary,market,books,spec)
    none=decision(control,market,{},spec)
    probe=decision(primary,market,books,spec,probe_side=spec['execution_probe_side'])
    evidence=dict(market=market,book_files=files,protocol_sha256=digest(spec_path.read_bytes()),
                  primary=main,no_feed_control=none,previous=previous,execution_probe=probe)
    fingerprint=digest(json.dumps(evidence,sort_keys=True).encode())
    out.mkdir(parents=True,exist_ok=True)
    db=ledger or out/'ledger.sqlite3'
    execution=dict(kind='decision',**main)
    untraded=dict(kind='control',**none)
    writes=[append(db,fingerprint,'primary',execution),append(db,fingerprint,'control',untraded)]
    cash=D(spec['starting_cash'])
    payout=None
    if probe['status']=='filled':
        writes.append(append(db,fingerprint,'execution_probe',dict(kind='mechanical_test_only',**probe)))
        cost=D(probe['cash_cost'])
        qty=D(probe['shares'])
        payout=qty*D(market['payout'][probe['token']])
        cash=cash-cost+payout
        settlement=dict(settled_at=market['closed'],payout=str(payout),cash_after=str(cash),profit=str(payout-cost))
        writes.append(append(db,fingerprint,'settlement',settlement))
        # Independently recompute capital, fee, and slippage from the per-level records.
        reconstructed=sum(D(f['shares'])*D(f['px'])+unit_fee(D(f['px']),D(spec['fee_rate_scenario']))*D(f['shares'])
                          for f in probe['fills'])
        midpoint=(D(probe['signal_book']['best_bid'])+D(probe['signal_book']['best_ask']))/2
        if reconstructed!=cost or abs(sum(map(D,probe['attribution'].values()))-(cost-midpoint*qty))>D('1e-18'):
            raise ValueError('Independent cash and cost reconciliation failed')
    else:
        settlement=None
    retry=[append(db,fingerprint,'primary',execution),append(db,fingerprint,'control',untraded)]
    if settlement:
        retry.append(append(db,fingerprint,'execution_probe',dict(kind='mechanical_test_only',**probe)))
        retry.append(append(db,fingerprint,'settlement',settlement))
    if any(retry) or none['status']!='no_trade':
        raise ValueError('Restart duplicate or invalid missing-feed control')
    def prior_book(token):
        book=next((b for b in reversed(books[token]) if b['received']<=parse_time(previous['at'])),None)
        return quote_ref(book) if book else None
    before=prior_book(main['token']) if 'token' in main else None
    record(out/'result.json',dict(**evidence,decision_input_fingerprint=fingerprint,
        probability_change_home=str(D(primary['p_home'])-D(previous['p_home'])),previous_book=before,
        probe_settlement=settlement,probe_starting_cash=str(spec['starting_cash']),probe_ending_cash=str(cash),
        strategy_profit=None,
        inserted_records=sum(writes),restart_duplicate_records=sum(retry),orders_submitted=0))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('archive','capture','spec','out'):
        p.add_argument(name,type=Path)
    p.add_argument('--ledger',type=Path)
    a=p.parse_args()
    run(a.archive,a.capture,a.spec,a.out,a.ledger)
