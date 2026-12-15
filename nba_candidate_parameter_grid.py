"""Run a small, paired execution sensitivity grid on the retired development cohort."""
import argparse
from itertools import product
from pathlib import Path

from nba_executable_entry_candidate import candidate
from nba_period_compare import prepare, read
from nba_score_time_execution_study import event_inputs
from study_sources import digest, record


def run(args):
    forecasts=read(args.forecasts)
    protocol=read(args.protocol)
    base={**read(Path(protocol['intraday_rules'])),'allow_intraday_sell':False,'entry_market_weight':'0'}
    a=args.archive
    inputs=prepare(a,a/'prior.csv.gz',a/'boundaries.json',a/'books/hours',a/'pregame-quotes.json')
    rows=forecasts['predictions']
    earlier={f['at']:f['train_through'] for f in forecasts['folds']}
    if any(earlier[r['date']]>=r['date'] for r in rows):
        raise ValueError('Forecast dates are not walk-forward')
    contracts,events,_=event_inputs(rows,inputs,a/'summaries',protocol,base)
    anchored=[{**e,'entry_p_home':e['prices']['frozen_anchor']} if e['kind']=='checkpoint' else e for e in events]
    comparisons=(('market',events,'market'),('frozen_blend',anchored,'market'),
                 ('score_time',events,'all_periods'),('score_time_q1',events,'q1_only'))
    trials=[]
    for edge,stake in product(('0.02','0.03','0.04'),('5','10')):
        policy={**base,'entry_min_edge':edge,'single_entry_cash_cap':stake}
        for label,stream,mode in comparisons:
            result=candidate(stream,contracts,policy,mode,False)
            trials.append(dict(model=label,edge=edge,stake=stake,
                               **{k:v for k,v in result.items() if k!='checkpoint_decisions'}))
    record(args.output,dict(scope='Retired development cohort, isolated intraday entries',
                            forecasts_sha256=digest(args.forecasts.read_bytes()),
                            protocol_sha256=digest(args.protocol.read_bytes()),
                            games=len(contracts),checkpoints=len(rows),trials=trials,
                            selected_parameters=None,orders_submitted=0))
    for row in trials:
        if row['fills']:
            print(row['model'],row['edge'],row['stake'],row['fills'],row['net_profit'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('forecasts','protocol','archive','output'):
        parser.add_argument(name,type=Path)
    run(parser.parse_args())
