"""Compare the locked pregame portfolio with and without three intraday decisions."""
import argparse
import csv
import gzip
import json
import random
from collections import Counter, defaultdict
from datetime import timedelta
from decimal import Decimal as D
from pathlib import Path

from scipy.special import logit

from nba_event_predict import predict
from nba_games import parse_time
from nba_live_events import normalize
from nba_paper import contracts, strategy
from nba_portfolio_forward import drawdown, run
from study_market_data import SPEC
from study_sources import digest, record


def read(path):
    return json.loads(path.read_bytes())


def prepare(archive, predictions, boundaries, hours, pregame_quotes):
    assets, _ = contracts(archive, predictions)
    finals = {g['game_id']: g for g in read(archive/'independent-finals.json')['games']}
    by_game = defaultdict(dict)
    for item in assets.values():
        if item['settled_at']:
            gid = item['game_id']
            by_game[gid]['home' if item['team']==finals[gid]['home'] else 'away'] = item
    prior = {}
    with gzip.open(predictions, 'rt') as stream:
        for row in csv.DictReader(stream):
            prior[row['game_id']] = float(row['selected_platt'])
    pregame = read(pregame_quotes)
    if any(not q['settled_at'] or q['timing']!='first_half_hour' for q in pregame):
        raise ValueError('Invalid pregame receipt')
    books = defaultdict(list)
    for file in sorted(hours.glob('*.json')):
        for row in read(file)['rows']:
            books[row['game_id'], row['period']].append(row)
    return by_game, prior, pregame, books, read(boundaries)['rows']


def observations(gid, path, receipt, model, prior):
    raw = path.read_bytes()
    if digest(raw) != receipt['sha256']:
        raise ValueError('ESPN source hash mismatch')
    doc = json.loads(raw)
    result = {}
    for point in receipt['checkpoints']:
        # Only expose the prefix through the boundary to the feature builder.
        prefix = {**doc, 'plays':doc['plays'][:point['index']+1]}
        competition, = doc['header']['competitions']
        prefix['header'] = {**doc['header'], 'competitions':[
            {**competition,'status':{'type':{'state':'in'}}}]}
        _, _, _, states, _, _ = normalize(json.dumps(prefix), gid)
        state = states[-1]
        if state['period'] != point['period'] or state['seconds_left'] or list(state['score']) != point['score']:
            raise ValueError('Raw period prefix differs from audited checkpoint')
        result[point['period']] = predict(model,state,float(logit(prior)),False)['home']
    return result


def event_id(row):
    return f"{row['file']}:{row['ordinal']}"


def ledger_buckets(journal):
    report = {i: dict(signals=0,buy_fills=0,sell_fills=0,partial_fills=0,unfilled=0,
                      fees=D(0),net_profit=D(0),equity=[D(1000)]) for i in range(4)}
    positions = {}
    period_of = {}
    previous_cash = D(1000)
    for row in journal:
        kind, gid = row['kind'], row['game_id']
        if kind=='signal':
            period_of[row['event_id']] = int(row['event_id'].rsplit(':',1)[1])
            report[period_of[row['event_id']]]['signals']+=1
        elif kind=='unfilled':
            report[period_of[row['order_id']]]['unfilled']+=1
        elif kind in ('opening_fill','fill','settlement'):
            cash = D(row['cash'])
            amount = cash-previous_cash
            previous_cash = cash
            if kind=='opening_fill' or (kind=='fill' and row['side']=='buy'):
                period = 0 if kind=='opening_fill' else period_of[row['order_id']]
                positions[gid] = (period,D(row['shares']),-amount)
                box = report[period]
                box['signals']+=kind=='opening_fill'
                box['buy_fills']+=1
                box['partial_fills']+=bool(row.get('partial'))
                box['fees']+=D(row['fees'])
                continue
            entry_period, shares, cost = positions[gid]
            quantity = D(row['shares'])
            allocated = cost*quantity/shares
            if kind=='fill':
                period = period_of[row['order_id']]
                report[period]['sell_fills']+=1
                report[period]['partial_fills']+=bool(row.get('partial'))
                report[period]['fees']+=D(row['fees'])
                if quantity<shares:
                    positions[gid]=(entry_period,shares-quantity,cost-allocated)
                else:
                    positions.pop(gid)
            else:
                period = entry_period
                positions.pop(gid)
            box = report[period]
            box['net_profit']+=amount-allocated
            box['equity'].append(D(1000)+box['net_profit'])
    for box in report.values():
        box['max_realized_drawdown']=str(drawdown(box.pop('equity')))
        for key in ('fees','net_profit'):
            box[key]=str(box[key])
    return report


def per_game_cash_flows(journal):
    result = defaultdict(D)
    previous = D(1000)
    for row in journal:
        if row['kind'] in ('opening_fill','fill','settlement'):
            current = D(row['cash'])
            result[row['game_id']] += current-previous
            previous = current
    return result


def action_effects(journal, events, contracts):
    """Attribute a replay's P&L change to additional buys and exits against terminal payout."""
    payout = {e['game_id']:e['payout'] for e in events if e['kind']=='settlement'}
    owned = {}
    buy_hypothetical_hold = D(0)
    sale_vs_hold = D(0)
    for row in journal:
        gid = row['game_id']
        if row['kind']=='opening_fill':
            owned[gid]=row['token']
        elif row['kind']=='signal' and row['side']=='buy':
            owned[gid]=row['token']
        elif row['kind']=='fill':
            terminal_value = D(row['shares'])*D(payout[gid][owned[gid]])
            if owned[gid] not in contracts[gid]['tokens'].values():
                raise ValueError('Attributed fill token does not belong to game')
            if row['side']=='buy':
                buy_hypothetical_hold+=terminal_value-D(row['gross'])-D(row['fees'])
            else:
                sale_vs_hold+=D(row['gross'])-D(row['fees'])-terminal_value
    return dict(additional_buys_if_held=str(buy_hypothetical_hold), exits_vs_hold=str(sale_vs_hold),
                total_incremental=str(buy_hypothetical_hold+sale_vs_hold))


def paired_effect(cohort, pregame, baseline, combined):
    b = per_game_cash_flows(baseline['journal'])
    c = per_game_cash_flows(combined['journal'])
    dates = {q['game_id']:q['date'] for q in pregame}
    by_date = defaultdict(list)
    per_game = []
    for gid in sorted(cohort):
        difference = c[gid]-b[gid]
        by_date[dates[gid]].append(float(difference))
        per_game.append(dict(game_id=gid,date=dates[gid],pregame=str(b[gid]),
                             combined=str(c[gid]),incremental=str(difference)))
    rng = random.Random(76113)
    days = [by_date[d] for d in sorted(by_date)]
    bootstrap = []
    for _ in range(4000):
        sampled = rng.choices(days,k=len(days))
        bootstrap.append(sum(map(sum,sampled))/sum(map(len,sampled)))
    bootstrap.sort()
    return dict(per_game=per_game, days=len(days),
                net_incremental=str(sum(c.values())-sum(b.values())),
                bootstrap_day_cluster_interval_per_game=[bootstrap[100],bootstrap[3899]])


def compare(inputs, summaries, protocol, delay, restrict_to=None, allow_partial=False,
            portfolio_overrides=None, require_minimum=False):
    mapped, prior, pregame, books, periods = inputs
    for name in ('checkpoint_model','intraday_rules'):
        if digest(Path(protocol[name]).read_bytes())!=protocol[f'{name}_sha256']:
            raise ValueError(f'Frozen {name} changed')
    model = read(Path(protocol['checkpoint_model']))
    paper = read(SPEC)
    spec = {**read(Path(protocol['intraday_rules'])),**(portfolio_overrides or {})}
    cohort, gaps, all_events, contract_map = [], [], [], {}
    pre_ids = {q['game_id'] for q in pregame}
    age = timedelta(seconds=spec['book_max_age_seconds'])
    lag = timedelta(seconds=delay)
    for row in periods:
        gid = row['game_id']
        if restrict_to is not None and gid not in restrict_to:
            continue
        if gid not in pre_ids or len(mapped.get(gid,{}))!=2 or 'checkpoints' not in row:
            gaps.append(dict(game_id=gid,reason='missing_pregame_book_settlement_or_boundary'))
            continue
        accepted, missing, period_events = [], [], {}
        for checkpoint in row['checkpoints']:
            q = checkpoint['period']
            at = parse_time(checkpoint['source_at'])+lag
            cap = min(parse_time(checkpoint['next_period_source_at'])-timedelta(milliseconds=1),
                      at+timedelta(seconds=spec['execution_delay_seconds']+spec['execution_max_wait_seconds']))
            stream = sorted((b for b in books[gid,q] if parse_time(b['at'])<=cap),
                            key=lambda b:(b['at'],b['source_at'],b['file'],b['ordinal']))
            last = {}
            for b in stream:
                if parse_time(b['at'])<=at:
                    last[b['token']] = b
            if not any(b['valid'] and timedelta(0)<=at-parse_time(b['source_at'])<=age
                       and parse_time(b['at'])<at for b in last.values()):
                missing.append(q)
                continue
            accepted.append(q)
            period_events[q] = (at,stream)
        if missing:
            gaps.append(dict(game_id=gid,reason='missing_fresh_native_book',periods=missing))
        if not accepted or (missing and not allow_partial):
            continue
        try:
            model_p = observations(gid,summaries/f'{gid}.json',row,model,prior[gid])
        except (ValueError,KeyError,IndexError) as exc:
            gaps.append(dict(game_id=gid,reason='period_model_prefix_invalid',detail=str(exc)))
            continue
        cohort.append(gid)
        teams = mapped[gid]
        payout = {x['token']:str(x['payout']) for x in teams.values()}
        close = teams['home']['settled_at']
        contract_map[gid] = dict(tokens={side:x['token'] for side,x in teams.items()},fee_rate=protocol['fee_rate_scenario'])
        all_events.append(dict(id=f'{gid}:settlement',kind='settlement',game_id=gid,at=close,payout=payout))
        added = set()
        for q in accepted:
            at, stream = period_events[q]
            all_events.append(dict(id=f'{gid}:quarter:{q}',game_id=gid,kind='checkpoint',
                                   at=at.isoformat(),period=q,p_home=model_p[q]))
            for b in stream:
                bid, stamp = event_id(b), parse_time(b['at'])
                if bid in added or stamp>=parse_time(close) or stamp==at:
                    continue
                added.add(bid)
                all_events.append(dict(id=bid,game_id=gid,kind='book',token=b['token'],at=b['at'],
                    source_at=b['source_at'],open=b['valid'],bids=b['bids'] if b['valid'] else [],
                    asks=b['asks'] if b['valid'] else []))
    if not cohort or (require_minimum and len(cohort)<protocol['minimum_independent_games']):
        return dict(games=len(cohort),gaps=gaps,passes_minimum=False)
    cohort_ids = set(cohort)
    baseline = strategy([p for p in pregame if p['game_id'] in cohort_ids],*paper['primary'],starting=paper['starting_cash'])
    _, edge, _, fee, slip = paper['primary']
    pregame_signals = {q['game_id'] for q in pregame if q['game_id'] in cohort_ids
                       and (q['asks'][0][0]+slip)*(1+fee)<1
                       and q['p']-(q['asks'][0][0]+slip)*(1+fee)>=edge}
    opens = [dict(id=f"{r['game_id']}:opening",kind='opening_fill',game_id=r['game_id'], at=r['time'],
                  token=r['token'],shares=r['shares'],cost=r['cost'],fees=sum(f['fee'] for f in r['fills']))
             for r in baseline['ledger'] if r['kind']=='local_fill']
    through = max(e['at'] for e in all_events)
    common = dict(contracts=contract_map,evaluated_through=through,planned_games=cohort,mode='historical_period_replay')
    baseline_run = run(dict(**common,events=opens+[e for e in all_events if e['kind']=='settlement']),spec)
    combined = run(dict(**common,events=opens+all_events),spec)
    if baseline['profit'] is not None and abs(float(baseline_run['net_profit'])-baseline['profit'])>1e-8:
        raise ValueError('Original and seeded pregame ledger differ')
    for value in (baseline_run,combined):
        value['period_attribution']=ledger_buckets(value['journal'])
        value['period_attribution'][0]['signals']=len(pregame_signals)
        if abs(sum(D(x['net_profit']) for x in value['period_attribution'].values())-D(value['net_profit']))>D('1e-8'):
            raise ValueError('Period attribution fails cash reconciliation')
    pair = paired_effect(cohort,pregame,baseline_run,combined)
    actions = action_effects(combined['journal'],all_events,contract_map)
    if abs(D(actions['total_incremental'])-D(pair['net_incremental']))>D('1e-8'):
        raise ValueError('Action attribution conflicts with paired P&L')
    return dict(games=len(cohort),passes_minimum=len(cohort)>=protocol['minimum_independent_games'],
                gaps=gaps,baseline=baseline_run,combined=combined,action_effects=actions,paired_effect=pair)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('protocol','archive','predictions','boundaries','summaries','hours','pregame_quotes','output'):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    spec = read(args.protocol)
    inputs = prepare(args.archive,args.predictions,args.boundaries,args.hours,args.pregame_quotes)
    delays = [spec['source_latency_seconds'],*spec['source_latency_sensitivity_seconds']]
    rows = {lag:compare(inputs,args.summaries,spec,lag) for lag in delays}
    expanded = {lag:compare(inputs,args.summaries,spec,lag,allow_partial=True) for lag in delays}
    intersection = set.intersection(*(set(r.get('combined',{}).get('planned_games',[])) for r in rows.values()))
    paired = {}
    for lag in delays:
        result = compare(inputs,args.summaries,spec,lag,intersection)
        paired[lag] = dict(games=result['games'], **{
            key: {k:v for k,v in result[key].items() if k in
                  ('net_profit','fill_rate','max_realized_drawdown','period_attribution')}
            for key in ('baseline','combined') if key in result})
    record(args.output,dict(protocol_sha256=digest(args.protocol.read_bytes()),
           prediction_sha256=digest(args.predictions.read_bytes()),
           pregame_quotes_sha256=digest(args.pregame_quotes.read_bytes()),
           delay_scenarios=rows, expanded_coverage_delay_scenarios=expanded,
           common_cohort_delay_sensitivity=paired))
    print({lag:(row['games'],row['passes_minimum'],row.get('combined',{}).get('net_profit'),
                dict(Counter(g['reason'] for g in row['gaps']))) for lag,row in rows.items()})
    print('At least one real period book:',{lag:row['games'] for lag,row in expanded.items()})
