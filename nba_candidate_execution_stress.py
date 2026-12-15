"""Replay latency and fee scenarios on the same early native order books."""
import argparse
from collections import Counter
from itertools import product
from pathlib import Path

from nba_executable_entry_candidate import candidate
from nba_period_compare import prepare,read
from nba_score_time_execution_study import event_inputs
from study_sources import digest,record

DELAYS=(1,3,5,10)
FEE_RATES=('0','0.05','0.10')


def study(args):
    forecasts=read(args.forecasts)
    protocol=read(args.protocol)
    policy={**read(Path(protocol['intraday_rules'])),'allow_intraday_sell':False,'entry_market_weight':'0'}
    archive=args.archive
    source=prepare(archive,archive/'prior.csv.gz',archive/'boundaries.json',archive/'books/hours',
                   archive/'pregame-quotes.json')
    calibrated=forecasts['predictions']
    folds={row['at']:row['train_through'] for row in forecasts['folds']}
    if any(folds[row['date']]>=row['date'] for row in calibrated):
        raise ValueError('Non-forward forecast')
    # Build a stream wide enough for all scenarios, then let the engine
    # independently apply each scenario's arrival and expiry.
    widest={**policy,'execution_delay_seconds':max(DELAYS)}
    maximum=protocol['source_latency_seconds']+max(DELAYS)+policy['execution_max_wait_seconds']
    if maximum>protocol['archive_book_window_after_boundary_seconds']:
        raise ValueError('Scenario requires a wider native archive window')
    contracts,events,rows=event_inputs(calibrated,source,archive/'summaries',protocol,widest)
    results=[]
    for delay,fee in product(DELAYS,FEE_RATES):
        spec={**policy,'execution_delay_seconds':delay}
        fees={gid:{**contract,'fee_rate':fee} for gid,contract in contracts.items()}
        result=candidate(events,fees,spec,'all_periods',False)
        receipts=[row for row in result.pop('journal') if row['kind'] in ('signal','fill','unfilled','settlement')]
        result.pop('checkpoint_decisions')
        results.append(dict(delay_seconds=delay,fee_rate=fee,**result,
                            unfilled_reasons=dict(Counter(x['reason'] for x in receipts if x['kind']=='unfilled')),
                            execution_receipts=receipts))
    record(args.output,dict(scope='Retired development data; fixed three-point edge and ten-dollar cap',
                            games=len(contracts),checkpoints=len(rows),scenarios=results,
                            forecast_sha256=digest(args.forecasts.read_bytes()),
                            protocol_sha256=digest(args.protocol.read_bytes()),orders_submitted=0))
    for row in results:
        print(row['delay_seconds'],row['fee_rate'],row['signals'],row['fills'],row['net_profit'],row['unfilled_reasons'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('forecasts','protocol','archive','output'):
        parser.add_argument(name,type=Path)
    study(parser.parse_args())
