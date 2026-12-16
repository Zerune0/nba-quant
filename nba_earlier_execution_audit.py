"""Audit earlier native-book entries under fixed conservative execution scenarios."""
import argparse
from decimal import Decimal as D
from datetime import timedelta
from pathlib import Path

from nba_executable_entry_candidate import candidate
from nba_games import parse_time
from nba_period_compare import observations,prepare,read
from nba_portfolio_forward import levels,unit_fee
from nba_score_time_execution_study import event_inputs
from study_sources import digest,record

SCENARIOS=(
    ('reference',1,'0.05','0.25'),
    ('conservative',3,'0.05','0.10'),
    ('very_conservative',5,'0.075','0.05'),
    ('severe',10,'0.10','0.025'),
)
LAST_DATE='2026-10-29'


def arrival_gap(events,signal,max_age):
    arrival,deadline=map(parse_time,(signal['arrival'],signal['deadline']))
    updates=[e for e in events if e['kind']=='book' and e['token']==signal['token']
             and arrival<=parse_time(e['at'])<=deadline]
    fresh=[]
    for book in updates:
        received,source=map(parse_time,(book['at'],book['source_at']))
        if source>=arrival and timedelta(0)<=received-source<=timedelta(seconds=max_age):
            fresh.append(book)
    if not updates:
        return 'no_same_side_update_in_window'
    if not fresh:
        return 'no_fresh_source_update_after_arrival'
    if not any(book['open'] for book in fresh):
        return 'fresh_updates_have_invalid_books'
    return 'additional_engine_rejection'


def evidence(result,events,contracts,depth,edge,max_age):
    by_id={e['id']:e for e in events}
    journal=result['journal']
    outcomes={r['order_id']:r for r in journal if r['kind'] in ('fill','unfilled')}
    audited=[]
    for signal in (r for r in journal if r['kind']=='signal'):
        outcome=outcomes[signal['event_id']]
        gid=signal['game_id']
        limit=D(signal['limit'])
        fee_rate=D(contracts[gid]['fee_rate'])
        quote=dict(game_id=gid,decision_at=signal['at'],order_id=signal['event_id'],
                   arrival=signal['arrival'],limit=str(limit),status=outcome['kind'],
                   reason=outcome.get('reason'))
        if outcome.get('reason')=='arrival_book_timeout':
            quote['archive_gap']=arrival_gap(events,signal,max_age)
        if outcome.get('book_id'):
            book=by_id[outcome['book_id']]
            asks=levels(book['asks'],False)
            best=asks[0][0]
            unit_cost=best+unit_fee(best,fee_rate)
            quote.update(book_id=book['id'],quote_received_at=book['at'],
                         arrival_ask=str(best),arrival_best_all_in=str(unit_cost),
                         net_edge_at_best=str(limit+D(edge)-unit_cost),
                         above_required_edge=str(limit-unit_cost),
                         admissible_displayed_shares=str(sum(q for p,q in asks
                                                            if p+unit_fee(p,fee_rate)<=limit)),
                         depth_fraction=depth)
        audited.append(quote)
    return audited


def earlier_inputs(args, *, later_replay=False):
    protocol=read(args.protocol)
    spec={**read(Path(protocol['intraday_rules'])),'allow_intraday_sell':False,'entry_market_weight':'0'}
    a=args.archive
    inputs=prepare(a,a/'prior.csv.gz',a/'boundaries.json',a/'books/hours',a/'pregame-quotes.json')
    dates={g['game_id']:g['date'] for g in read(a/'independent-finals.json')['games']}
    comparison_rows=read(args.excluded)['predictions']
    excluded={r['game_id'] for r in comparison_rows}
    comparison_points={(r['game_id'],r['period']) for r in comparison_rows}
    model_path=Path(protocol['checkpoint_model'])
    model=read(model_path)
    mask={gid for gid,day in dates.items() if day<=LAST_DATE}
    if mask&excluded:
        raise ValueError('Earlier cohort overlaps the previously evaluated games')
    if later_replay:
        if any(dates.get(r['game_id'])!=r['date'] or r['date']<=LAST_DATE for r in comparison_rows):
            raise ValueError('Later comparison rows have conflicting dates')
        mask=excluded
    probes=[]
    for boundary in inputs[-1]:
        gid=boundary['game_id']
        if gid not in mask or len(inputs[0].get(gid,{}))!=2 or 'checkpoints' not in boundary:
            continue
        p=observations(gid,a/'summaries'/f'{gid}.json',boundary,model,inputs[1][gid])
        for q in boundary['checkpoints']:
            if later_replay and (gid,q['period']) not in comparison_points:
                continue
            probes.append(dict(game_id=gid,date=dates[gid],period=q['period'],entry_p_home=p[q['period']]))
    if later_replay and {(r['game_id'],r['period']) for r in probes}!=comparison_points:
        raise ValueError('Later cohort does not have every registered forecast checkpoint')
    widest={**spec,'execution_delay_seconds':max(delay for _,delay,_,_ in SCENARIOS)}
    if protocol['source_latency_seconds']+widest['execution_delay_seconds']+spec['execution_max_wait_seconds']>protocol['archive_book_window_after_boundary_seconds']:
        raise ValueError('Scenario falls outside native snapshot coverage')
    contracts,events,_=event_inputs(probes,inputs,a/'summaries',protocol,widest)
    return contracts,events,probes,spec,model_path


def study(args):
    contracts,events,probes,spec,model_path=earlier_inputs(args)
    trials=[]
    for label,delay,fee,depth in SCENARIOS:
        policy={**spec,'execution_delay_seconds':delay,'max_snapshot_depth_fraction':depth}
        fees={gid:{**c,'fee_rate':fee} for gid,c in contracts.items()}
        result=candidate(events,fees,policy,'market',False)
        trials.append(dict(scenario=label,delay=delay,fee_rate=fee,depth=depth,
                           order_evidence=evidence(result,events,fees,depth,spec['entry_min_edge'],
                                                   spec['book_max_age_seconds']),
                           **{k:v for k,v in result.items() if k!='checkpoint_decisions'}))
        print(label,result['signals'],result['fills'],result['net_profit'])
    record(args.out,dict(scope='Earlier native execution audit with prior-season event model',
                         model_sha256=digest(model_path.read_bytes()),
                         excluded_sha256=digest(args.excluded.read_bytes()),games=len(contracts),
                         checkpoints=len(probes),registered_last_date=LAST_DATE,scenarios=trials,
                         selected_parameters=None,orders_submitted=0))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('archive','protocol','excluded','out'):
        parser.add_argument(name,type=Path)
    study(parser.parse_args())
