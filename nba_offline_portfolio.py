"""Replay a fixed, offline portfolio into an idempotent settlement ledger."""
import argparse
import json
import os
import sqlite3
import tempfile
from collections import defaultdict
from decimal import Decimal as D
from pathlib import Path

from nba_executable_entry_candidate import checked_books,qualify
from nba_games import parse_time
from nba_portfolio_forward import levels,run,unit_fee
from study_sources import digest

ROOT=Path(__file__).resolve().parent
PRIORITY={'book':0,'opening_fill':1,'checkpoint':2,'settlement':3}


def ordered(events):
    return sorted(events,key=lambda e:(parse_time(e['at']),PRIORITY[e['kind']],e['id']))


def engine(doc, events, through, policy):
    return run(dict(mode='historical_period_replay',contracts=doc['contracts'],
                    planned_games=doc['planned_games'],events=events,evaluated_through=through),policy)


def reconcile(journal, starting, contracts, details=None):
    cash=D(starting)
    inventory=defaultdict(D)
    fees=buys=sells=payout=D(0)
    settled=set()
    for row in journal:
        kind,gid=row['kind'],row['game_id']
        before=inventory.get(gid,D(0))
        if kind=='opening_fill':
            quantity,cost,fee=(D(row[k]) for k in ('shares','cost','fees'))
            if inventory[gid]:
                raise ValueError('Opening position already exists')
            buys+=cost-fee
            fees+=fee
            cash-=cost
            inventory[gid]=quantity
        elif kind=='fill':
            quantity,gross,fee=(D(row[k]) for k in ('shares','gross','fees'))
            fills=[tuple(map(D,level)) for level in row['levels']]
            rate=D(contracts[gid]['fee_rate'])
            if (sum(q for _,q,_ in fills)!=quantity or sum(p*q for p,q,_ in fills)!=gross
                    or sum(f for _,_,f in fills)!=fee
                    or any(unit_fee(p,rate)*q!=f for p,q,f in fills)):
                raise ValueError('Price, quantity or fee fails level-level reconciliation')
            fees+=fee
            if row['side']=='buy':
                buys+=gross
                cash-=gross+fee
                inventory[gid]+=quantity
            else:
                sells+=gross
                cash+=gross-fee
                inventory[gid]-=quantity
        elif kind=='settlement':
            if gid in settled or inventory[gid]!=D(row['shares']):
                raise ValueError('Duplicate settlement or unreconciled shares')
            settled.add(gid)
            value=inventory.pop(gid)*D(row['payout'])
            payout+=value
            cash+=value
        else:
            continue
        if cash!=D(row['cash']) or inventory.get(gid,D(0))<0:
            raise ValueError('Cash or shares differ from execution ledger')
        if details is not None:
            details.append(dict(game_id=gid,at=row['at'],kind=kind,side=row.get('side'),
                                shares_before=str(before),shares_after=str(inventory.get(gid,D(0))),
                                fee=row.get('fees','0'),cash=str(cash)))
    if any(inventory.values()):
        raise ValueError('Unsettled inventory')
    return {key:str(value) for key,value in dict(starting_cash=D(starting),buys_gross=buys,
                sells_gross=sells,fees=fees,settlement_payout=payout,ending_cash=cash).items()}


def replay(doc, policy):
    events=ordered(doc['events'])
    if len({e['id'] for e in events})!=len(events):
        raise ValueError('Duplicate input event')
    terminal_games=[e['game_id'] for e in events if e['kind']=='settlement']
    if sorted(terminal_games)!=sorted(doc['contracts']) or sorted(doc['planned_games'])!=sorted(terminal_games):
        raise ValueError('Every planned contract requires one terminal event')
    actual=[]
    latest={}
    decisions={}
    potential_inventory=set()
    for event in events:
        kind,gid=event['kind'],event['game_id']
        if kind=='book':
            token=event['token']
            prev=latest.get(token)
            if prev and parse_time(event['source_at'])<parse_time(prev['source_at']):
                latest[token]={**event,'open':False,'source_at':prev['source_at']}
            else:
                bids,asks=levels(event['bids'],True),levels(event['asks'],False)
                latest[token]={**event,'open':event['open'] and bool(bids and asks and bids[0][0]<asks[0][0])}
        elif kind=='opening_fill':
            potential_inventory.add(gid)
        elif kind=='checkpoint':
            # Replay only the already-admitted prefix to derive the position.
            # The frozen engine remains the sole authority on fills and capital.
            journal=engine(doc,actual,event['at'],policy)['journal'] if gid in potential_inventory else ()
            filled=[r for r in journal if r['game_id']==gid and r['kind'] in ('fill','opening_fill')]
            held=sum((D(r['shares'])*(-1 if r.get('side')=='sell' else 1) for r in filled),D(0))
            contract=doc['contracts'][gid]
            choice=None
            if held:
                books,reason=checked_books(latest,event,contract,policy,False)
                opening=filled[0]
                token=opening['token'] if opening['kind']=='opening_fill' else next(
                    r['token'] for r in journal if r['kind']=='signal'
                    and r['event_id']==opening['order_id'])
                side,=[s for s,t in contract['tokens'].items() if t==token]
                if not reason and side not in books:
                    reason='missing_held_side'
                if not reason:
                    choice=dict(p_home=event['exit_p_home'],side=side,source_book=books[side]['id'])
            elif policy.get('research_dynamic_risk') and not event.get('research_entry_allowed',True):
                reason='research_opportunity_gate'
            else:
                choice,reason=qualify(latest,event,contract,policy,'all_periods',False)
            decisions[event['id']]=dict(reason=reason or 'eligible_exit',choice=choice)
            if choice is None:
                continue
            potential_inventory.add(gid)
            event={**event,'p_home':choice['p_home']}
        actual.append(event)
    report=engine(doc,actual,doc['evaluated_through'],policy)
    for row in report['journal']:
        if row['kind']=='signal':
            choice=decisions[row['event_id']]['choice']
            if (row['token']!=doc['contracts'][row['game_id']]['tokens'][choice['side']]
                    or row['signal_book_id']!=choice['source_book']):
                raise ValueError('Execution diverged from the checked side or book')
    details=[]
    balance=reconcile(report['journal'],policy['starting_cash'],doc['contracts'],details)
    if (report['ending_cash']!=balance['ending_cash'] or report['fees']!=balance['fees']
            or report['pending_positions'] or report['counts'].get('pending_orders')):
        raise ValueError('Replay did not fully reconcile')
    return dict(scope=doc['scope'],research_only=True,orders_submitted=0,gate_decisions=decisions,
                reconciliation=balance,accounting_trace=details,portfolio=report)


def encoded(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)


def persist(path, key, result, interrupt_at=None):
    path.parent.mkdir(parents=True,exist_ok=True)
    payload=encoded(result)
    entries=[encoded(row) for row in result['portfolio']['journal']]
    with sqlite3.connect(path,timeout=30) as db:
        db.execute('PRAGMA foreign_keys=ON')
        db.execute('CREATE TABLE IF NOT EXISTS runs (id TEXT PRIMARY KEY, result TEXT NOT NULL)')
        db.execute('CREATE TABLE IF NOT EXISTS ledger (run_id TEXT REFERENCES runs(id), ordinal INTEGER, event TEXT NOT NULL, PRIMARY KEY (run_id, ordinal))')
        db.execute('BEGIN IMMEDIATE')
        existing=db.execute('SELECT result FROM runs WHERE id=?',(key,)).fetchone()
        if existing is None:
            db.execute('INSERT INTO runs VALUES (?,?)',(key,payload))
            db.executemany('INSERT INTO ledger VALUES (?,?,?)',((key,i,row) for i,row in enumerate(entries)))
        stored=db.execute('SELECT ordinal,event FROM ledger WHERE run_id=? ORDER BY ordinal',(key,)).fetchall()
        if (existing is not None and existing[0]!=payload) or stored!=list(enumerate(entries)):
            raise ValueError('Persisted offline ledger differs from deterministic replay')
        if interrupt_at=='before_commit':
            os._exit(75)
    return dict(run_id=key,status='already_committed' if existing else 'committed',ledger_rows=len(stored),
                ending_cash=result['reconciliation']['ending_cash'])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True,help='Directory for the ledger and reproducible output')
    p.add_argument('--fixture',type=Path,default=ROOT/'learning/offline_portfolio_fixture.json')
    p.add_argument('--interrupt-at',choices=['before_commit','after_commit'],
                   help='Inject a hard process stop for offline acceptance testing')
    args=p.parse_args()
    proto=ROOT/'experiments/portfolio-forward/protocol.json'
    payload,raw_policy=args.fixture.read_bytes(),proto.read_bytes()
    doc=json.loads(payload)
    if doc['protocol_sha256']!=digest(raw_policy):
        raise ValueError('Fixture does not match the existing portfolio policy')
    policy={**json.loads(raw_policy),'entry_market_weight':'0'}
    result=replay(doc,policy)
    fingerprint={name:digest((ROOT/name).read_bytes()) for name in
                 ('nba_offline_portfolio.py','nba_executable_entry_candidate.py','nba_portfolio_forward.py')}
    key=digest(encoded(dict(input=digest(payload),protocol=digest(raw_policy),implementation=fingerprint)).encode())
    receipt=persist(args.out/'ledger.sqlite3',key,result,args.interrupt_at)
    if args.interrupt_at=='after_commit':
        os._exit(75)
    output=args.out/(key+'.json')
    if output.exists():
        if json.loads(output.read_bytes())!=result:
            raise ValueError('Published local result differs from replay')
    else:
        with tempfile.NamedTemporaryFile(mode='w',dir=args.out,delete=False,encoding='utf-8') as temp:
            provisional=Path(temp.name)
            try:
                temp.write(json.dumps(result,indent=2,allow_nan=False)+'\n')
                temp.flush()
                provisional.replace(output)
            finally:
                provisional.unlink(missing_ok=True)
    print(encoded(receipt))


if __name__=='__main__':
    main()
