"""Select entry/exit policies on dated earlier books and guard independent evaluation."""
import argparse
import math
from collections import defaultdict
from datetime import timedelta
from pathlib import Path

from nba_games import parse_time
from nba_period_compare import compare, observations, prepare, read
from study_sources import digest, record


def policy_code():
    root = Path(__file__).resolve().parent
    names = ('nba_period_ablation.py','nba_period_compare.py','nba_portfolio_forward.py',
             'nba_period_elo_prior.py','nba_paper.py','nba_event_predict.py','nba_event_models.py')
    return {name:digest((root/name).read_bytes()) for name in names}


def configs(weight, margin):
    return {
        'pregame':dict(allow_intraday_buy=False,allow_intraday_sell=False),
        'buy_only':dict(allow_intraday_buy=True,allow_intraday_sell=False,entry_market_weight=str(weight)),
        'sell_only':dict(allow_intraday_buy=False,allow_intraday_sell=True,exit_min_bid_above_model=margin),
        'buy_and_sell':dict(allow_intraday_buy=True,allow_intraday_sell=True,entry_market_weight=str(weight),
                            exit_min_bid_above_model=margin),
    }


def anchor_trials(inputs, summaries, base, weights):
    mapped, priors, _, books, checkpoints = inputs
    events = read(Path(base['checkpoint_model']))
    policy = read(Path(base['intraday_rules']))
    lag = timedelta(seconds=base['source_latency_seconds'])
    age = timedelta(seconds=policy['book_max_age_seconds'])
    losses = {w:defaultdict(list) for w in weights}
    for row in checkpoints:
        gid = row['game_id']
        teams = mapped.get(gid,{})
        if len(teams)!=2 or gid not in priors or 'checkpoints' not in row:
            continue
        raw = observations(gid,summaries/f'{gid}.json',row,events,priors[gid])
        for q in row['checkpoints']:
            at = parse_time(q['source_at'])+lag
            last = {}
            for book in sorted(books[gid,q['period']],key=lambda b:(b['at'],b['source_at'],b['file'],b['ordinal'])):
                if parse_time(book['at'])<at:
                    last[book['token']]=book
            for side in ('home','away'):
                book = last.get(teams[side]['token'])
                if (not book or not book['valid']
                        or not timedelta(0)<=at-parse_time(book['source_at'])<=age):
                    continue
                mid = (book['bids'][-1][0]+book['asks'][0][0])/2
                anchor = mid if side=='home' else 1-mid
                for weight in weights:
                    p = (1-weight)*raw[q['period']]+weight*anchor
                    truth_p = p if teams['home']['payout'] else 1-p
                    losses[weight][gid].append(-math.log(max(1e-15,truth_p)))
                break
    output = []
    for weight, games in losses.items():
        if not games:
            raise ValueError('No earlier cases with a genuine fresh market anchor')
        means = [sum(v)/len(v) for v in games.values()]
        output.append(dict(weight=weight,games=len(games),checkpoints=sum(map(len,games.values())),
                           log_loss=sum(means)/len(means)))
    return output


def score_card(result):
    if 'combined' not in result:
        return dict(games=result['games'],qualified=False)
    report = result['combined']
    return dict(games=result['games'],net_profit=report['net_profit'],
                fill_rate=report['fill_rate'],max_realized_drawdown=report['max_realized_drawdown'],
                counts=report['counts'],period_attribution=report['period_attribution'])


def develop(inputs, summaries, base, design):
    weights = design['entry_market_weights']
    entries = anchor_trials(inputs,summaries,base,weights)
    model = min(entries,key=lambda x:(x['log_loss'],x['weight']))
    margins = design['exit_margins']
    delta = base['source_latency_seconds']
    exits = []
    for bucket in entries:
        trial = compare(inputs,summaries,base,delta,
                        portfolio_overrides=configs(bucket['weight'],margins[0])['buy_only'])
        bucket['same_game_buy_only']=score_card(trial)
    for threshold in margins:
        trial = compare(inputs,summaries,base,delta,
                        portfolio_overrides=configs(model['weight'],threshold)['sell_only'])
        exits.append(dict(threshold=threshold,metrics=score_card(trial),
                          incremental=trial.get('paired_effect',{}).get('net_incremental')))
    enough = exits[0]['metrics']['games']>=design['minimum_development_games_with_pregame_and_three_periods']
    choice = max((r for r in exits if r['incremental'] is not None),
                 key=lambda r:(float(r['incremental']),-float(r['threshold'])),default=None)
    return dict(entry_trials=entries,exit_trials=exits,ready_to_freeze=enough and choice is not None,
                entry_weight=model['weight'],exit_margin=choice['threshold'] if choice else None)


def allowed(day, design):
    return (design['untouched_historical_start']<=day<=design['untouched_historical_end']
            or day>=design['untouched_future_start'])


def run(args):
    design, base = read(args.design), read(args.protocol)
    base['minimum_independent_games']=design['minimum_complete_games']
    independent = read(args.archive/'independent-finals.json')['games']
    ids = {g['game_id'] for g in independent}
    if len(ids)!=len(independent):
        raise ValueError('Duplicate candidate games')
    if args.mode=='develop':
        if any(not design['development_start']<=g['date']<=design['development_end'] for g in independent):
            raise ValueError('Non-development game in development ledger')
    else:
        if not args.lock:
            raise ValueError('A frozen policy is required before evaluation')
        freeze = read(args.lock)
        if not freeze['selection']['ready_to_freeze'] or freeze['design_sha256']!=digest(args.design.read_bytes()):
            raise ValueError('Ineligible or mismatched policy lock')
        if freeze['protocol_sha256']!=digest(args.protocol.read_bytes()):
            raise ValueError('Base execution policy changed')
        if freeze['policy_code_sha256']!=policy_code():
            raise ValueError('Replay code differs from frozen policy')
        if any(not allowed(g['date'],design) for g in independent):
            raise ValueError('Previously used or out-of-scope evaluation game')
        if ids.intersection(freeze['development_ids']):
            raise ValueError('Development/evaluation overlap')
        if len(ids)<design['minimum_complete_games']:
            record(args.output,dict(status='candidate_floor_not_met',candidate_games=len(ids),scores=None))
            return
    inputs = prepare(args.archive,args.predictions,args.boundaries,args.hours,args.pregame_quotes)
    if any(r['game_id'] not in ids for r in inputs[-1]):
        raise ValueError('Boundary receipts contain games outside the registered partition')
    if args.mode=='develop':
        selection = develop(inputs,args.summaries,base,design)
        record(args.output,dict(selection=selection,development_ids=sorted(ids),
               design_sha256=digest(args.design.read_bytes()),protocol_sha256=digest(args.protocol.read_bytes()),
               policy_code_sha256=policy_code(),
               inputs={k:digest(getattr(args,k).read_bytes()) for k in ('predictions','boundaries','pregame_quotes')}))
    else:
        policy = freeze['selection']
        results = {}
        for label, overrides in configs(policy['entry_weight'],policy['exit_margin']).items():
            result = compare(inputs,args.summaries,base,base['source_latency_seconds'],
                             portfolio_overrides=overrides,require_minimum=True)
            if not result['passes_minimum']:
                record(args.output,dict(status='complete_book_floor_not_met',**result))
                return
            results[label]=result
        cohorts = {tuple(r['combined']['planned_games']) for r in results.values()}
        if len(cohorts)!=1:
            raise ValueError('Different cohorts between ablation arms')
        record(args.output,dict(status='verified',lock_sha256=digest(args.lock.read_bytes()),arms=results))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['develop','evaluate'])
    for name in ('design','protocol','archive','predictions','boundaries','summaries','hours','pregame_quotes','output'):
        p.add_argument(name,type=Path)
    p.add_argument('--lock',type=Path)
    run(p.parse_args())
