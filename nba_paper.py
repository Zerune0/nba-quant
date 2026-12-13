"""Replay timestamped native NBA contract books. All fills and balances exist only in this process."""
import argparse
import csv
import gzip
import itertools
import json
import math
from collections import Counter
from datetime import timedelta
from pathlib import Path

from nba_games import parse_time
from nba_identity import team_code
from study_market_data import SPEC
from study_sources import digest, record


def contracts(root, prediction_file):
    manifest=json.loads((root/'events/manifest.json').read_bytes())
    games={g['game_id']:g for g in json.loads((root/'schedule/games.json').read_bytes())['games']}
    with gzip.open(prediction_file,'rt') as f:
        preds={r['game_id']:r for r in csv.DictReader(f)}
    assets, skipped = {},[]
    for entry in manifest:
        gid=entry['game_id']
        g=games.get(gid)
        if g is None or 'error' in entry or gid not in preds:
            skipped.append(dict(game_id=gid,reason='missing_metadata_or_prediction'))
            continue
        raw=(root/'events'/(gid+'.json')).read_bytes()
        if digest(raw)!=entry['sha256']:
            raise ValueError('Metadata fingerprint changed')
        event=json.loads(raw)
        markets=[m for m in event['markets'] if m.get('sportsMarketType')=='moneyline' and m.get('slug')==event['slug']]
        if len(markets)!=1:
            skipped.append(dict(game_id=gid,reason='ambiguous_full_game_moneyline'))
            continue
        m=markets[0]
        outcomes=[team_code(x) for x in json.loads(m['outcomes'])]
        pred=preds[gid]
        if (set(outcomes)!={g['home'],g['away']} or (pred['home'],pred['away'])!=(g['home'],g['away'])
                or abs((parse_time(m['gameStartTime'])-parse_time(g['start_utc'])).total_seconds())>900):
            skipped.append(dict(game_id=gid,reason='market_schedule_mismatch'))
            continue
        tokens=json.loads(m['clobTokenIds'])
        prices=list(map(float,json.loads(m['outcomePrices'])))
        if len(tokens)!=2 or len(set(tokens))!=2:
            raise ValueError('Invalid outcome tokens')
        closed=m.get('closedTime')
        settled=(m.get('closed') is True and m.get('umaResolutionStatus')=='resolved' and sorted(prices)==[0.,1.]
                 and closed and parse_time(closed)>parse_time(g['start_utc'])
                 and outcomes[prices.index(1.)]==(g['home'] if g['home_score']>g['away_score'] else g['away']))
        for i,token in enumerate(tokens):
            asset=int(token).to_bytes(32,'big')
            if asset in assets:
                raise ValueError('Duplicate outcome token')
            p=float(pred['selected_platt'])
            assets[asset]=dict(game_id=gid,date=g['date'],token=token,market=m['conditionId'],team=outcomes[i],
                               start=g['start_utc'],p=p if outcomes[i]==g['home'] else 1-p,
                               settled_at=parse_time(closed).isoformat() if settled else None,
                               payout=prices[i] if settled else None)
    return assets, skipped


def eligible_levels(levels):
    output=sorted((float(x['price']),float(x['size'])) for x in levels or [])
    if (not output or any(not (0<px<1 and size>0 and math.isfinite(size)) for px,size in output)
            or len({px for px,_ in output})!=len(output)):
        return []
    return output


def extraction(root,predictions):
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    assets,skipped=contracts(root,predictions)
    archive=root/'market-books'
    files=json.loads((archive/'manifest.json').read_bytes())['files']
    quotes={}
    counts=Counter()
    for f in files:
        path=archive/f['name']
        if digest(path.read_bytes())!=f['sha256']:
            raise ValueError('Historical book differs from published checksum')
        cols=['timestamp','recv_lag_ms','row_ordinal','event_type','asset_id','market','asks','bids']
        for batch in pq.ParquetFile(path).iter_batches(batch_size=32000,columns=cols):
            token_col=batch.column('asset_id').cast(pa.binary())
            mask=pc.and_(pc.equal(batch.column('event_type').cast(pa.string()),'book'),
                         pc.is_in(token_col,value_set=pa.array(list(assets),type=pa.binary())))
            for r in batch.filter(mask).to_pylist():
                item=assets[r['asset_id']]
                ts=r['timestamp']
                lag=r['recv_lag_ms']
                if item['date']!=f['name'][:10]:
                    continue
                counts['matched_book_rows']+=1
                if lag is None or not 0<=lag<=5000 or bytes.fromhex(item['market'][2:])!=r['market']:
                    counts['timing_or_market_rejected']+=1
                    continue
                received=ts+timedelta(milliseconds=lag)
                if received.strftime('%Y-%m-%dT%H')!=f['name'][:13] or received>=parse_time(item['start']):
                    counts['outside_window_or_started']+=1
                    continue
                timing='first_half_hour' if received.minute<30 else 'second_half_hour'
                k=(item['token'],timing)
                order=(received,ts,int(r['row_ordinal']))
                if k in quotes and order>=quotes[k][0]:
                    continue
                asks=eligible_levels(r['asks'])
                bids=eligible_levels(r['bids'])
                if not asks or not bids or bids[-1][0]>=asks[0][0]:
                    counts['invalid_book_examined']+=1
                    continue
                quotes[k]=(order,dict(**item,timing=timing,received=received.isoformat(),event_time=ts.isoformat(),
                                      source_file=f['name'],row_ordinal=int(r['row_ordinal']),asks=asks,bid=bids[-1][0]))
    return [v[1] for v in sorted(quotes.values(),key=lambda x:(x[0],x[1]['token']))],dict(counts),skipped


def strategy(quotes,timing,edge,stake,fee,slip,starting=1000):
    cash=starting
    peak=starting
    drawdown=0.
    pending={}
    occupied=set()
    ledger=[]
    by_date={}
    def mark():
        nonlocal peak,drawdown
        equity=cash+sum(order['cost'] for order in pending.values())
        peak=max(peak,equity)
        drawdown=max(drawdown,1-equity/peak)
        return equity
    def settle(before):
        nonlocal cash
        settled=sorted((o['settled_at'],gid) for gid,o in pending.items() if o['settled_at'] and
                       (before is None or parse_time(o['settled_at'])<=before))
        for when,together in itertools.groupby(settled,key=lambda item:item[0]):
            for _,gid in together:
                order=pending.pop(gid)
                cash+=order['shares']*order['payout']
                ledger.append(dict(kind='local_settlement',game_id=gid,time=when,cash=cash,payout=order['payout']))
            by_date[when[:10]]=mark()
    candidates=sorted((q for q in quotes if q['timing']==timing),key=lambda q:(parse_time(q['received']),q['token']))
    for q in candidates:
        now=parse_time(q['received'])
        settle(now)
        if q['game_id'] in occupied or now>=parse_time(q['start']):
            continue
        price=(q['asks'][0][0]+slip)*(1+fee)
        p=q['p']
        if not math.isfinite(p) or not 0<=p<=1:
            raise ValueError('Invalid probability')
        log=dict(game_id=q['game_id'],token=q['token'],time=q['received'],team=q['team'],prob=p,top_cost=price)
        if price>=1 or p-price<edge:
            ledger.append(dict(**log,kind='no_signal'))
            continue
        equity=mark()
        budget=min(cash,10 if stake=='fixed_10' else equity*min(.02,.25*(p-price)/(1-price)))
        cost=shares=0.
        fills=[]
        for ask,depth in q['asks']:
            px=ask+slip
            unit=px*(1+fee)
            if unit>=1 or p-unit<edge:
                break
            size=min(depth,max(0,budget-cost)/unit)
            if size<=1e-10:
                break
            cost+=size*unit
            shares+=size
            fills.append(dict(ask=ask,price_after_slip=px,shares=size,fee=size*px*fee))
        if shares:
            cash-=cost
            occupied.add(q['game_id'])
            pending[q['game_id']]=dict(cost=cost,shares=shares,settled_at=q['settled_at'],payout=q['payout'])
            ledger.append(dict(**log,kind='local_fill',budget=budget,cost=cost,shares=shares,fills=fills,cash=cash))
    settle(None)
    valid=bool(occupied) and not pending
    return dict(timing=timing,edge=edge,stake=stake,fee=fee,slip=slip,quotes=len(candidates),orders=len(occupied),
                unsettled=len(pending),profit=cash-starting if valid else None,
                return_fraction=cash/starting-1 if valid else None,max_realized_drawdown=drawdown if valid else None,
                daily_settled_equity=by_date,ledger=ledger,orders_submitted=0)


def run(root,predictions,out):
    quotes,counts,skipped=extraction(root,predictions)
    spec=json.loads(SPEC.read_bytes())
    record(out/'observations.json',quotes)
    trials=[]
    for params in itertools.product(spec['timing'],spec['edge'],spec['stake'],spec['fee_fraction_of_notional'],spec['slippage_absolute']):
        result=strategy(quotes,*params,starting=spec['starting_cash'])
        name=f'{len(trials):02d}.json'
        record(out/'ledgers'/name,result.pop('ledger'))
        trials.append(dict(result,ledger='ledgers/'+name))
    primary=next(t for t in trials if [t[k] for k in ('timing','edge','stake','fee','slip')]==spec['primary'])
    # Model comparison holds the market windows, costs, stake and order-book universe fixed.
    with gzip.open(predictions, 'rt') as handle:
        game_rows = {r['game_id']: r for r in csv.DictReader(handle)}
    model_rows = {}
    columns = ('home_prior','elo','logistic','random_forest','xgboost','lightgbm','blend','selected_platt')
    for column in columns:
        labelled = []
        for q in quotes:
            game = game_rows[q['game_id']]
            p_home = float(game[column])
            labelled.append(dict(q, p=p_home if q['team']==game['home'] else 1-p_home))
        result = strategy(labelled,*spec['primary'],starting=spec['starting_cash'])
        ledger = 'model-ledgers/'+column+'.json'
        record(out/ledger,result.pop('ledger'))
        model_rows[column] = dict(result,ledger=ledger)
    record(out/'by_model.json',model_rows)
    record(out/'results.json',dict(mode='historical_local_dry_run',venue='Polymarket international CLOB via PendulumFlow',
           book_filters=counts,metadata_exclusions=skipped,quoted_games=len({q['game_id'] for q in quotes}),
           direct_book_snapshots=len(quotes),primary=primary,trials=trials,predictions_sha256=digest(predictions.read_bytes()),
           config_sha256=digest(SPEC.read_bytes()),orders_submitted=0))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',required=True,type=Path)
    p.add_argument('--predictions',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    try:
        run(a.data,a.predictions,a.out)
    except Exception as error:
        record(a.out/'failure.json',dict(error=str(error),kind=type(error).__name__))
        raise
