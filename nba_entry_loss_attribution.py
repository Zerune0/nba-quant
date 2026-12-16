"""Explain settled entry P&L using native signal and execution books."""
import argparse
from decimal import Decimal as D
from pathlib import Path

from nba_period_compare import read
from study_sources import digest,record

EDGE=D('.03')
PARTS=('expected_net','outcome_surprise','signal_spread_cost','delay_cost','depth_cost','fees')


def attribute(scenario,books):
    journal=scenario['journal']
    signals={e['event_id']:e for e in journal if e['kind']=='signal'}
    payouts={e['game_id']:D(e['payout']) for e in journal if e['kind']=='settlement'}
    rows=[]
    for fill in (e for e in journal if e['kind']=='fill'):
        order=signals[fill['order_id']]
        start=books[order['signal_book_id']]
        arrival=books[fill['book_id']]
        if ({start['token'],arrival['token']}!={order['token']}
                or {start['game_id'],arrival['game_id']}!={fill['game_id']}):
            raise ValueError('Fill book provenance differs')
        quantity,gross,fee=(D(fill[k]) for k in ('shares','gross','fees'))
        signal_ask=D(str(start['asks'][0][0]))
        signal_mid=(D(str(start['bids'][-1][0]))+signal_ask)/2
        arrival_ask=D(str(arrival['asks'][0][0]))
        arrival_mid=(D(str(arrival['bids'][-1][0]))+arrival_ask)/2
        market=quantity*signal_mid
        probability=D(order['limit'])+EDGE
        paid=payouts[fill['game_id']]
        terms=dict(expected_net=quantity*probability-gross-fee,
                   outcome_surprise=quantity*(paid-probability),
                   signal_spread_cost=quantity*signal_ask-market,
                   delay_cost=quantity*(arrival_ask-signal_ask),
                   depth_cost=gross-quantity*arrival_ask,fees=fee)
        realized=quantity*paid-gross-fee
        if abs(terms['expected_net']+terms['outcome_surprise']-realized)>D('1e-18'):
            raise ValueError('Expected P&L does not reconcile')
        if abs(sum(terms[k] for k in PARTS[2:])-(gross+fee-market))>D('1e-18'):
            raise ValueError('Execution cost does not reconcile')
        rows.append(dict(game_id=fill['game_id'],order_id=fill['order_id'],model_probability=str(probability),
                         signal_mid=str(signal_mid),arrival_mid=str(arrival_mid),payout=str(paid),
                         expected_net_at_arrival_mid=str(quantity*arrival_mid-gross-fee),
                         realized_net=str(realized),shares=str(quantity),
                         **{key:str(value) for key,value in terms.items()}))
    totals={key:str(sum(D(r[key]) for r in rows)) for key in (*PARTS,'realized_net','expected_net_at_arrival_mid')}
    if abs(D(scenario['net_profit'])-D(totals['realized_net']))>D('1e-18'):
        raise ValueError('Settlement P&L differs from audited execution')
    return dict(name=scenario['scenario'],orders=rows,totals=totals)


def study(args):
    books={}
    for f in sorted(args.hours.glob('*.json')):
        for row in read(f)['rows']:
            key=f"{row['file']}:{row['ordinal']}"
            if key in books and books[key]!=row:
                raise ValueError('Conflicting native book rows')
            books[key]=row
    source=read(args.execution)
    output=[attribute(s,books) for s in source['scenarios']]
    record(args.out,dict(scope='Previously recorded early execution cases; attribution only',
                         execution_sha256=digest(args.execution.read_bytes()),scenarios=output))
    for row in output:
        print(row['name'],row['totals'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('execution','hours','out'):
        p.add_argument(name,type=Path)
    study(p.parse_args())
