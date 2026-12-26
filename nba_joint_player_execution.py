"""Chronological research-only trade-parameter grid on existing early native books."""
import argparse
from itertools import product
from pathlib import Path
from decimal import Decimal as D

from nba_early_market_features import read, evaluate
from nba_games import parse_time
from nba_offline_portfolio import replay
from nba_period_compare import prepare
from nba_score_time_execution_study import event_inputs
from study_sources import digest, record

MODELS = ('market', 'score_time', 'reference', 'season_0.75', 'season_1.0', 'recent_weight_0.0')


def trial(rows, inputs, args, protocol, base, config):
    model, edge, stake, sell = config
    policy = {**base, 'entry_min_edge':edge, 'single_entry_cash_cap':stake, 'allow_intraday_sell':sell}
    forecasts = [{**r,'entry_p_home':r['predictions'][model]} for r in rows]
    contracts, events, _ = event_inputs(forecasts, inputs, args.archive/'summaries', protocol, policy)
    events = [{**e,'exit_p_home':e['entry_p_home']} if e['kind']=='checkpoint' else e for e in events]
    doc = dict(scope='Early development joint execution', contracts=contracts, events=events,
               planned_games=sorted(contracts), evaluated_through=max(e['at'] for e in events))
    result = replay(doc, policy)['portfolio']
    return {k:result[k] for k in ('counts','net_profit','max_realized_drawdown','fill_rate','fees','journal')}


def rank(config, daily):
    values = [d[config] for d in daily]
    profit = sum(D(r['net_profit']) for r in values)
    risk = max((D(r['max_realized_drawdown'] or '0') for r in values), default=D(0))
    fills = sum(r['counts'].get('filled_orders',0) for r in values)
    return (profit - D(1000)*risk, profit, -risk, fills)


def main(args):
    source = read(args.forecasts)
    rows = source['predictions']
    protocol = read(args.protocol)
    base = source['policy']
    archive = args.archive
    inputs = prepare(archive,archive/'prior.csv.gz',archive/'boundaries.json',archive/'books/hours',archive/'pregame-quotes.json')
    grid = tuple(c for c in product(args.models, ('0.02','0.03','0.05'), ('5','10'), (False,True)))
    dates = sorted({r['date'] for r in rows})
    daily, selected = [], []
    prior_settlement = None
    reference = ('reference','0.03','10',False)
    for day in dates:
        subset = [r for r in rows if r['date']==day]
        boundaries = {r['game_id']:r for r in inputs[-1]}
        first = min(parse_time(next(p['source_at'] for p in boundaries[r['game_id']]['checkpoints'] if p['period']==r['period'])) for r in subset)
        if prior_settlement is not None and prior_settlement >= first:
            raise ValueError('Previous selection day has not settled before current checkpoints')
        chosen = max(grid, key=lambda c:rank(c,daily)) if daily else reference
        results = {c:trial(subset,inputs,args,protocol,base,c) for c in grid}
        # Selection observes only already settled days; no later-day scores enter it.
        selected.append(dict(date=day,configuration=chosen,training_dates=dates[:len(daily)],
                             metrics=evaluate(subset,chosen[0]),execution=results[chosen]))
        daily.append(results)
        prior_settlement = max(parse_time(inputs[0][r['game_id']]['home']['settled_at']) for r in subset)
        print(day,chosen,results[chosen]['net_profit'],flush=True)
    summaries = []
    for c in grid:
        total = trial(rows,inputs,args,protocol,base,c)
        summaries.append(dict(config=c,metrics=evaluate(rows,c[0]),execution=total))
    record(args.out,dict(scope='Previously explored early market development only; no independent claims',
                         grid=grid, forecasts_sha256=digest(args.forecasts.read_bytes()),
                         policy=base,dates=dates,selected_by_day=selected,
                         daily=[dict(date=day,trials=[dict(config=c,execution=r) for c,r in d.items()]) for day,d in zip(dates,daily)],
                         summaries=summaries,production_selection=None,orders_submitted=0))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('archive','forecasts','protocol','out'):
        p.add_argument(name,type=Path)
    p.add_argument('--models', nargs='+', default=MODELS)
    main(p.parse_args())
