"""Recompute published results and distinguish software checks from pending live acceptance."""
import argparse
import hashlib
import json
from decimal import Decimal
from pathlib import Path

ROOT=Path(__file__).resolve().parent
D=Decimal


def load(file):
    return json.loads(file.read_bytes())


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def check(condition,message):
    if not condition:
        raise ValueError(message)


def event(root):
    folder=root/'experiments/event-execution-acceptance'
    result=load(folder/'result.json')
    verification=load(folder/'verification.json')
    protocol=load(folder/'protocol.json')
    check(sha(folder/'protocol.json')==result['protocol_sha256'],'Execution protocol hash mismatch')
    probe=result['execution_probe']
    rate=D(protocol['fee_rate_scenario'])
    shares=cash_cost=fee=D(0)
    for fill in probe['fills']:
        price,quantity,available=map(D,(fill['px'],fill['shares'],fill['available']))
        check(0<quantity<=available and 0<price<1,'Fill is outside visible book')
        charge=quantity*rate*price*(1-price)
        check(charge==D(fill['fee']),'Fee differs from frozen formula')
        fee+=charge
        shares+=quantity
        cash_cost+=quantity*price+charge
    settlement=result['probe_settlement']
    payout=shares*D(result['market']['payout'][probe['token']])
    cash=D(protocol['starting_cash'])-cash_cost+payout
    check((shares,cash_cost,fee,cash)==tuple(map(D,(probe['shares'],probe['cash_cost'],
        probe['fee'],result['probe_ending_cash']))),'Execution totals did not reconcile')
    check(payout==D(settlement['payout']) and payout-cash_cost==D(settlement['profit']),
          'Settlement totals did not reconcile')
    check(result['primary']['status']=='no_trade' and result['strategy_profit'] is None and
          result['no_feed_control']['status']=='no_trade','Unexpected strategy result')
    restart=verification['restart']
    check(restart['added_entries']==restart['duplicate_entries']==0 and
          restart['same_probe_cash']==str(cash),'Restart evidence differs')
    return dict(shares=str(shares),fee=str(fee),probe_cash=str(cash),strategy_orders=0,
                verification_scope='published receipts; use event-replay for raw-input verification')


def ensemble(root):
    folder=root/'experiments/paired-model-ensembles'
    claims=load(folder/'verification.json')
    data=load(folder/'results.json')
    check(sha(folder/'predictions.json.gz')==claims['predictions_sha256'],'Ensemble probabilities hash mismatch')
    for target,summary in data['results'].items():
        selection=load(folder/f'{target}-validation.json')
        check(summary['selected_pair']==selection['selected_pair'] and
              len(summary['pairs'])==claims['checks'][target]['pairs'],'Ensemble selection receipt mismatch')
    return claims['checks']


def portfolio(root,path):
    protocol=root/'experiments/portfolio-forward/protocol.json'
    if path is None:
        return dict(status='no_forward_report_supplied',protocol_sha256=sha(protocol))
    report=load(path)
    check(report['protocol_sha256']==sha(protocol),'Portfolio protocol hash mismatch')
    check(report['mode']=='prospective_public_dry_run' and report['orders_submitted']==0,
          'Portfolio output includes an unauthorized or non-forward mode')
    counts=report['counts']
    signals=[r for r in report['journal'] if r['kind']=='signal']
    fills=[r for r in report['journal'] if r['kind']=='fill']
    check(len(signals)==counts.get('orders',0) and len(fills)==counts.get('filled_orders',0),
          'Portfolio counts mismatch')
    fee=sum((D(r['fees']) for r in fills),D(0))
    check(fee==D(report['fees']),'Portfolio fees mismatch')
    expected=len(fills)/len(signals) if signals else None
    check(report['fill_rate']==expected,'Portfolio fill rate mismatch')
    spec=load(protocol)
    cash=D(spec['starting_cash'])
    positions={}
    for row in report['journal']:
        gid=row['game_id']
        if row['kind']=='fill':
            qty,gross,fee=map(D,(row['shares'],row['gross'],row['fees']))
            levels=[list(map(D,line)) for line in row['levels']]
            check(qty==sum(q for _,q,_ in levels) and gross==sum(p*q for p,q,_ in levels)
                  and fee==sum(f for _,_,f in levels),'Portfolio fill-level totals differ')
            if row['side']=='buy':
                cash-=gross+fee
                positions[gid]=positions.get(gid,D(0))+qty
            elif row['side']=='sell':
                check(positions.get(gid,D(0))>=qty,'Portfolio sold more shares than it held')
                cash+=gross-fee
                positions[gid]-=qty
            else:
                raise ValueError('Unknown portfolio side')
        elif row['kind']=='settlement':
            qty=positions.pop(gid,D(0))
            check(qty==D(row['shares']),'Settlement quantity differs from remaining shares')
            cash+=qty*D(row['payout'])
        else:
            continue
        check(cash>=0 and cash==D(row['cash']),'Portfolio cash ledger mismatch')
    check(cash==D(report['ending_cash']),'Final cash mismatch')
    check(sum(q>0 for q in positions.values())==report['pending_positions'],'Open positions mismatch')
    if report['net_profit'] is not None:
        check(not any(positions.values()) and
              cash-D(spec['starting_cash'])==D(report['net_profit']),'Portfolio net profit mismatch')
    for timeline_key,metric in [('marked_equity','max_marked_drawdown'),
                                ('realized_equity','max_realized_drawdown')]:
        peak=D(spec['starting_cash'])
        maximum=D(0)
        timeline=report[timeline_key]
        for row in timeline:
            value=D(row['equity'])
            peak=max(peak,value)
            maximum=max(maximum,(peak-value)/peak)
        expected=maximum if timeline else None
        reported=report[metric]
        check((D(reported) if reported is not None else None)==expected,'Drawdown differs from saved equity path')
    return dict(status='report_receipt_verified',orders=len(signals),fills=len(fills),net_profit=report['net_profit'],
                max_marked_drawdown=report['max_marked_drawdown'],coverage=report['coverage'])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--portfolio-report',type=Path)
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    result=dict(event_execution=event(a.root),ensembles=ensemble(a.root),portfolio=portfolio(a.root,a.portfolio_report))
    text=json.dumps(result,indent=2,ensure_ascii=False)+'\n'
    if a.out:
        with a.out.open('x',encoding='utf-8') as handle:
            handle.write(text)
    else:
        print(text,end='')


if __name__=='__main__':
    main()
