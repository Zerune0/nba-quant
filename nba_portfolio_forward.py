"""Event-time portfolio dry-run for fixed-entry orders and partial intragame exits."""
import argparse
import json
from collections import Counter
from datetime import timedelta
from decimal import Decimal, ROUND_DOWN
from pathlib import Path

from nba_event_execution import unit_fee
from nba_games import parse_time
from study_sources import digest, record

D=Decimal
QUANTUM=D('.00000001')


def levels(rows,descending):
    pairs=[(D(str(p)),D(str(q))) for p,q in rows]
    if (any(not (p.is_finite() and q.is_finite() and 0<p<1 and q>0) for p,q in pairs)
            or len({p for p,_ in pairs})!=len(pairs)):
        raise ValueError('Malformed price levels')
    return sorted(pairs,reverse=descending)


def sweep(levels_,side,amount,limit,rate,depth,used=None):
    """IOC calculation. Buy amount is reserved cash, sell amount is available shares."""
    remaining=amount
    fills=[]
    used={} if used is None else used
    for px,displayed in levels_:
        fee=unit_fee(px,rate)
        effective=px+fee if side=='buy' else px-fee
        if (side=='buy' and effective>limit) or (side=='sell' and effective<limit):
            break
        capacity=max(D(0),displayed*depth-used.get(px,D(0)))
        size=min(capacity,remaining/effective if side=='buy' else remaining).quantize(QUANTUM,rounding=ROUND_DOWN)
        if not size:
            continue
        remaining-=size*effective if side=='buy' else size
        fills.append((px,size,fee*size))
        used[px]=used.get(px,D(0))+size
        if remaining<QUANTUM:
            break
    return fills,remaining


def drawdown(values):
    peak=values[0]
    worst=D(0)
    for value in values:
        peak=max(peak,value)
        worst=max(worst,(peak-value)/peak)
    return worst


def run(doc,spec):
    opening=D(spec['starting_cash'])
    cash=opening
    positions={}
    pending={}
    latest={}
    used={}
    entered=set()
    settled=set()
    seen=set()
    counts=Counter()
    journal=[]
    marks=[opening]
    realized=[opening]
    valuation=[]
    realized_timeline=[]
    fees=D(0)
    max_cost=D(0)
    max_game_cost=D(0)
    max_reserved=D(0)
    max_capital=D(0)
    age=timedelta(seconds=spec['book_max_age_seconds'])
    delay=timedelta(seconds=spec['execution_delay_seconds'])
    wait=timedelta(seconds=spec['execution_max_wait_seconds'])
    depth=D(spec['max_snapshot_depth_fraction'])
    priority={'book':0,'opening_fill':1,'checkpoint':2,'settlement':3}
    ordered=sorted(doc['events'],key=lambda e:(parse_time(e['at']),priority[e['kind']],e['id']))
    if len({e['id'] for e in ordered})!=len(ordered):
        raise ValueError('Duplicate input event identity')
    contracts=doc['contracts']
    def push(kind,when,game,**details):
        journal.append(dict(kind=kind,at=when.isoformat(),game_id=game,**details))
    def fresh(book,now):
        return (book and book['open'] and timedelta(0)<=now-parse_time(book['source_at'])<=age
                and timedelta(0)<=now-parse_time(book['at'])<=age)
    def expire(when):
        for game,order in list(pending.items()):
            if when>order['deadline']:
                pending.pop(game)
                push('unfilled',order['deadline'],game,reason='arrival_book_timeout',order_id=order['id'])
    def mark(now):
        value=cash
        for position in positions.values():
            book=latest.get(position['token'])
            if not fresh(book,now):
                counts['incomplete_marks']+=1
                return
            fills,residual=sweep(levels(book['bids'],True),'sell',position['qty'],D(0),
                position['rate'],depth,dict(used.get((book['token'],book.get('book_revision',book['id'])),{})))
            if residual>=QUANTUM:
                counts['incomplete_marks']+=1
                return
            value+=sum(px*qty-fee for px,qty,fee in fills)
        marks.append(value)
        valuation.append(dict(at=now.isoformat(),equity=str(value)))
    for e in ordered:
        now=parse_time(e['at'])
        expire(now)
        game=e['game_id']
        if game not in contracts:
            raise ValueError('Event missing contract')
        contract=contracts[game]
        rate=D(contract['fee_rate'])
        if not rate.is_finite() or not 0<=rate<=1:
            raise ValueError('Invalid contract fee')
        if e['kind']=='opening_fill':
            if doc['mode']!='historical_period_replay' or game in entered or game in settled:
                raise ValueError('Invalid historical opening fill')
            token,qty,cost,fee=e['token'],D(e['shares']),D(e['cost']),D(e['fees'])
            if token not in contract['tokens'].values() or not 0<=fee<cost<=cash or qty<=0:
                raise ValueError('Invalid historical opening fill balances')
            cash-=cost
            fees+=fee
            positions[game]=dict(token=token,qty=qty,cost=cost,rate=rate)
            entered.add(game)
            push('opening_fill',now,game,token=token,shares=str(qty),cost=str(cost),fees=str(fee),cash=str(cash))
        elif e['kind']=='book':
            token=e['token']
            source_at=parse_time(e['source_at'])
            if token not in contract['tokens'].values() or source_at>now:
                raise ValueError('Unexpected token or future quote')
            if token in latest and source_at<parse_time(latest[token]['source_at']):
                counts['out_of_order_books']+=1
                latest[token]={**e,'open':False,'source_at':latest[token]['source_at']}
                mark(now)
                continue
            bids,asks=levels(e['bids'],True),levels(e['asks'],False)
            if not bids or not asks or bids[0][0]>=asks[0][0]:
                e={**e,'open':False}
            latest[token]=e
            order=pending.get(game)
            if order and order['token']==token and now>=order['arrival'] and source_at>=order['arrival'] and fresh(e,now):
                pending.pop(game)
                side=order['side']
                book_side=asks if side=='buy' else bids
                fills,remaining=sweep(book_side,side,order['amount'],order['limit'],rate,depth,
                                      used.setdefault((token,e.get('book_revision',e['id'])),{}))
                if not fills:
                    push('unfilled',now,game,reason='limit_or_depth',order_id=order['id'],book_id=e['id'])
                else:
                    qty=sum(q for _,q,_ in fills)
                    fee=sum(f for _,_,f in fills)
                    value=sum(p*q for p,q,_ in fills)
                    fees+=fee
                    if side=='buy':
                        cost=value+fee
                        cash-=cost
                        positions[game]=dict(token=token,qty=qty,cost=cost,rate=rate)
                        entered.add(game)
                    else:
                        position=positions[game]
                        position['cost']-=position['cost']*qty/position['qty']
                        position['qty']-=qty
                        cash+=value-fee
                        if not position['qty']:
                            positions.pop(game)
                        realized.append(cash+sum(p['cost'] for p in positions.values()))
                        realized_timeline.append(dict(at=now.isoformat(),equity=str(realized[-1])))
                    counts['filled_orders']+=1
                    counts['partial_orders']+=remaining>=QUANTUM
                    counts[f'{side}_fills']+=1
                    push('fill',now,game,side=side,order_id=order['id'],book_id=e['id'],
                         partial=remaining>=QUANTUM,residual=str(remaining),
                         shares=str(qty),gross=str(value),fees=str(fee),cash=str(cash),
                         delay_price_move=str(book_side[0][0]-order['quote']),
                         depth_price_move=str(value/qty-book_side[0][0]),
                         levels=[[str(px),str(q),str(f)] for px,q,f in fills])
            mark(now)
        elif e['kind']=='checkpoint':
            key=(game,e['period'])
            if key in seen or e['period'] not in spec['eligible_periods'] or game in settled:
                raise ValueError('Ineligible or duplicated checkpoint')
            seen.add(key)
            counts['observed_checkpoints']+=1
            p=D(e['p_home'])
            if not p.is_finite() or not 0<=p<=1:
                raise ValueError('Invalid forecast')
            candidates=[]
            reason='no_fresh_book'
            weight=D(spec.get('entry_market_weight','0'))
            if not 0<=weight<=1:
                raise ValueError('Invalid market anchor weight')
            entry_p=p
            if weight and game not in positions and game not in entered:
                for market_side in ('home','away'):
                    anchor_book=latest.get(contract['tokens'][market_side])
                    if fresh(anchor_book,now):
                        bid=levels(anchor_book['bids'],True)[0][0]
                        ask=levels(anchor_book['asks'],False)[0][0]
                        mid=(bid+ask)/2
                        home_mid=mid if market_side=='home' else 1-mid
                        entry_p=(1-weight)*p+weight*home_mid
                        break
            for side,token in contract['tokens'].items():
                book=latest.get(token)
                if not fresh(book,now):
                    continue
                prob=p if side=='home' else 1-p
                reason='edge_or_position_rule'
                if game in positions and spec.get('allow_intraday_sell',True):
                    pos=positions[game]
                    best=levels(book['bids'],True)[0][0]
                    limit=prob+D(spec['exit_min_bid_above_model'])
                    if token==pos['token'] and best-unit_fee(best,rate)>=limit:
                        candidates.append((best-unit_fee(best,rate)-limit,token,'sell',pos['qty'],limit,book,best))
                elif game not in entered and spec.get('allow_intraday_buy',True):
                    prob=entry_p if side=='home' else 1-entry_p
                    best=levels(book['asks'],False)[0][0]
                    limit=prob-D(e.get('research_entry_edge',spec['entry_min_edge']) if spec.get('research_dynamic_risk') else spec['entry_min_edge'])
                    net=limit-best-unit_fee(best,rate)
                    if net>=0:
                        reserved=sum(o['amount'] for o in pending.values() if o['side']=='buy')
                        deployed=sum(o['cost'] for o in positions.values())
                        available=min(cash-reserved,D(spec['single_entry_cash_cap']),D(spec['single_game_open_cost_cap']),
                                      D(spec['aggregate_open_cost_cap'])-deployed-reserved)
                        if spec.get('research_dynamic_risk') and 'research_kelly_fraction' in spec:
                            cost=best+unit_fee(best,rate)
                            fraction=D(spec['research_kelly_fraction'])
                            available=min(available,cash*fraction*max(D(0),(prob-cost)/(1-cost))) if cost<1 else D(0)
                        if available>=QUANTUM:
                            candidates.append((net,token,'buy',available,limit,book,best))
                        else:
                            reason='risk_cap'
            if candidates and game not in pending:
                _,token,side,amount,limit,book,quote=max(candidates,key=lambda q:(q[0],q[1]))
                pending[game]=dict(id=e['id'],token=token,side=side,amount=amount,limit=limit,quote=quote,
                                   arrival=now+delay,deadline=now+delay+wait)
                counts['orders']+=1
                push('signal',now,game,side=side,token=token,amount=str(amount),limit=str(limit),
                     arrival=pending[game]['arrival'].isoformat(),deadline=pending[game]['deadline'].isoformat(),
                     event_id=e['id'],signal_book_id=book['id'],source=e.get('source'))
            else:
                push('no_trade',now,game,event_id=e['id'],reason='pending' if game in pending else reason)
        else:
            if game in settled:
                raise ValueError('Duplicate settlement')
            settled.add(game)
            if game in pending:
                order=pending.pop(game)
                push('unfilled',now,game,reason='market_settled',order_id=order['id'])
            position=positions.pop(game,None)
            if position:
                payout=D(e['payout'][position['token']])
                if payout not in (D(0),D('.5'),D(1)):
                    raise ValueError('Unverified binary contract payout')
                cash+=position['qty']*payout
                push('settlement',now,game,payout=str(payout),shares=str(position['qty']),cash=str(cash),source=e.get('source'))
                realized.append(cash+sum(p['cost'] for p in positions.values()))
                realized_timeline.append(dict(at=now.isoformat(),equity=str(realized[-1])))
            mark(now)
        open_cost=sum(o['cost'] for o in positions.values())
        reserved_cash=sum(o['amount'] for o in pending.values() if o['side']=='buy')
        max_cost=max(max_cost,open_cost)
        max_reserved=max(max_reserved,reserved_cash)
        max_capital=max(max_capital,open_cost+reserved_cash)
        max_game_cost=max(max_game_cost,max((p['cost'] for p in positions.values()),default=D(0)))
        if cash<0:
            raise ValueError('Risk ledger overspent cash')
    if ordered:
        expire(parse_time(doc['evaluated_through']))
    if pending:
        counts['pending_orders']=len(pending)
    planned=doc['planned_games']
    opportunities=len(planned)*len(spec['eligible_periods'])
    published=doc['mode']=='prospective_public_dry_run'
    observed=counts['observed_checkpoints']
    complete=not positions and not pending
    profit=cash-opening if complete and ((published and observed and counts['orders'])
                                       or doc['mode']=='historical_period_replay') else None
    return dict(mode=doc['mode'],planned_games=planned,coverage=dict(expected_checkpoints=opportunities,
                observed_checkpoints=observed,missing_checkpoints=max(0,opportunities-observed)),
                counts=counts,net_profit=str(profit) if profit is not None else None,
                fill_rate=counts['filled_orders']/counts['orders'] if counts['orders'] else None,
                max_marked_drawdown=str(drawdown(marks)) if len(marks)>1 else None,
                max_realized_drawdown=str(drawdown(realized)) if len(realized)>1 else None,
                mark_count=len(marks)-1,max_open_cost=str(max_cost),max_game_open_cost=str(max_game_cost),
                max_reserved_cash=str(max_reserved),max_capital_committed=str(max_capital),
                pending_positions=len(positions),fees=str(fees),ending_cash=str(cash),
                journal=journal,marked_equity=valuation,realized_equity=realized_timeline,
                data_gaps=doc.get('data_gaps',[]),orders_submitted=0)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('protocol','input','out'):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    spec=json.loads(a.protocol.read_bytes())
    doc=json.loads(a.input.read_bytes())
    if doc['protocol_sha256']!=digest(a.protocol.read_bytes()):
        raise ValueError('Frozen protocol does not match observations')
    record(a.out,dict(**run(doc,spec),input_sha256=digest(a.input.read_bytes()),protocol_sha256=doc['protocol_sha256']))
