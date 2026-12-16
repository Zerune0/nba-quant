"""Joint entry, exit and position sizing audit on the earlier development games."""
import argparse
from itertools import product
from pathlib import Path

from nba_earlier_execution_audit import earlier_inputs
from nba_offline_portfolio import replay
from study_sources import digest,record

ENTRY_EDGES=('0.02','0.03','0.04')
EXIT_EDGES=('0.02','0.04','0.06')
STAKE_CAPS=('5','10')


def study(args):
    contracts,events,points,spec,_=earlier_inputs(args)
    events=[{**e,'exit_p_home':e['entry_p_home']} if e['kind']=='checkpoint' else e for e in events]
    # Apply the earlier conservative execution scenario consistently.
    contracts={gid:{**c,'fee_rate':'0.05'} for gid,c in contracts.items()}
    doc=dict(scope='Earlier development joint execution audit',contracts=contracts,events=events,
             planned_games=sorted(contracts),evaluated_through=max(e['at'] for e in events))
    trials=[]
    for enter,leave,stake in product(ENTRY_EDGES,EXIT_EDGES,STAKE_CAPS):
        policy={**spec,'entry_min_edge':enter,'exit_min_bid_above_model':leave,
                'single_entry_cash_cap':stake,'allow_intraday_sell':True,
                'execution_delay_seconds':3,'max_snapshot_depth_fraction':'0.10'}
        result=replay(doc,policy)['portfolio']
        journal=[r for r in result['journal'] if r['kind'] in ('signal','fill','unfilled','settlement')]
        trials.append(dict(entry=enter,exit=leave,stake=stake,counts=result['counts'],profit=result['net_profit'],
                           max_drawdown=result['max_realized_drawdown'],fill_rate=result['fill_rate'],
                           fees=result['fees'],journal=journal))
        print(enter,leave,stake,result['counts'].get('buy_fills',0),
              result['counts'].get('sell_fills',0),result['net_profit'])
    record(args.out,dict(scope=doc['scope'],games=len(contracts),checkpoints=len(points),
                         delay_seconds=3,depth_fraction='0.10',fee_rate='0.05',
                         excluded_forecast_sha256=digest(args.excluded.read_bytes()),trials=trials,
                         selected_parameters=None,orders_submitted=0))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('archive','protocol','excluded','out'):
        p.add_argument(name,type=Path)
    study(p.parse_args())
