"""Audit frozen NBA replay eligibility without scoring trades or changing policy."""
import argparse
from collections import Counter
from datetime import timedelta
from pathlib import Path

from nba_games import parse_time
from nba_period_ablation import allowed, policy_code
from nba_period_compare import compare, prepare, read
from study_sources import digest, record


def book_evidence(checkpoint, books, lag, age, delay, wait, settled_at):
    at = parse_time(checkpoint['source_at']) + lag
    next_period = parse_time(checkpoint['next_period_source_at'])
    close = parse_time(settled_at)
    cap = min(next_period-timedelta(milliseconds=1),at+delay+wait)
    stream = sorted((b for b in books if parse_time(b['at'])<=cap),
                    key=lambda b:(b['at'],b['source_at'],b['file'],b['ordinal']))
    latest = {}
    for b in stream:
        if parse_time(b['at'])<=at:
            latest[b['token']]=b
    usable = {token:b for token,b in latest.items()
              if b['valid'] and timedelta(0)<=at-parse_time(b['source_at'])<=age
              and parse_time(b['at'])<at}
    arrived = {}
    for b in stream:
        when, source = parse_time(b['at']),parse_time(b['source_at'])
        if (b['token'] in usable and b['valid'] and at+delay<=source<=when<close
                and when-source<=age):
            arrived.setdefault(b['token'],b)
    def references(rows):
        return [{k:b[k] for k in ('token','file','ordinal','at','source_at')} for b in rows.values()]
    return dict(period=checkpoint['period'], decision_at=at.isoformat(), signal_books=references(usable),
                arrival_books_same_side=references(arrived),
                gap=None if usable else ('no_snapshot_in_window' if not stream else 'no_fresh_valid_snapshot_before_signal'))


def audit(args):
    design, protocol, freeze = read(args.design),read(args.protocol),read(args.lock)
    for name in ('design','protocol'):
        if freeze[f'{name}_sha256']!=digest(getattr(args,name).read_bytes()):
            raise ValueError('Frozen input fingerprint mismatch')
    if not freeze['selection']['ready_to_freeze'] or freeze['policy_code_sha256']!=policy_code():
        raise ValueError('Frozen research code or policy changed')

    finals = read(args.archive/'independent-finals.json')['games']
    ids = {r['game_id'] for r in finals}
    if (len(ids)!=len(finals) or ids.intersection(freeze['development_ids'])
            or any(not allowed(r['date'],design) for r in finals)):
        raise ValueError('Out-of-scope holdout game')
    inputs = prepare(args.archive,args.predictions,args.boundaries,args.hours,args.pregame_quotes)
    mapped, _, pregame, books, boundaries = inputs
    latest = {r['game_id']:r for r in boundaries}
    if len(latest)!=len(boundaries) or set(latest)!=ids:
        raise ValueError('Period inventory differs from independent finals')
    pre_ids = {r['game_id'] for r in pregame}
    spec = read(Path(protocol['intraday_rules']))
    lag, age, delay, wait = map(lambda seconds:timedelta(seconds=seconds),
            (protocol['source_latency_seconds'],spec['book_max_age_seconds'],
             spec['execution_delay_seconds'],spec['execution_max_wait_seconds']))

    rows = []
    for final in finals:
        gid = final['game_id']
        checkpoint = latest[gid]
        team = mapped.get(gid,{})
        settled = len(team)==2 and bool(team['home']['settled_at'])
        period_rows = [dict(**book_evidence(q,books[gid,q['period']],lag,age,delay,wait,team['home']['settled_at']),
                            score_margin=abs(q['score'][0]-q['score'][1]))
                       for q in checkpoint.get('checkpoints',[]) if settled]
        rows.append(dict(game_id=gid,date=final['date'],settlement_verified=settled,
                         pregame_book=gid in pre_ids,boundary_count=len(checkpoint.get('checkpoints',[])),
                         all_three_signal_books=len(period_rows)==3 and all(r['signal_books'] for r in period_rows),
                         all_three_arrival_books=len(period_rows)==3 and all(r['arrival_books_same_side'] for r in period_rows),
                         periods=period_rows))
    result = compare(inputs,args.summaries,
                     {**protocol,'minimum_independent_games':max(len(ids)+1,design['minimum_complete_games'])},
                     protocol['source_latency_seconds'],require_minimum=True)
    gaps = {row['game_id']:row['reason'] for row in result['gaps']}
    for row in rows:
        row['eligible_for_frozen_replay']=row['game_id'] not in gaps
        row['replay_gap']=gaps.get(row['game_id'])
    if result['games']!=sum(r['eligible_for_frozen_replay'] for r in rows):
        raise ValueError('Coverage does not reconcile with frozen replay')
    counts = dict(candidates=len(rows),verified_settlements=sum(r['settlement_verified'] for r in rows),
                  with_pregame_book=sum(r['pregame_book'] for r in rows),
                  all_three_boundaries=sum(r['boundary_count']==3 for r in rows),
                  all_three_signal_books=sum(r['all_three_signal_books'] for r in rows),
                  all_three_arrival_books=sum(r['all_three_arrival_books'] for r in rows),
                  eligible_for_frozen_replay=result['games'],minimum=design['minimum_complete_games'],
                  additional_required=max(0,design['minimum_complete_games']-result['games']),
                  replay_gap_counts=dict(Counter(gaps.values())))
    periods={}
    for q in (1,2,3):
        period_rows=[p for row in rows for p in row['periods'] if p['period']==q]
        periods[q]=dict(audited=len(period_rows),signal_books=sum(bool(p['signal_books']) for p in period_rows),
                        arrival_books_same_side=sum(bool(p['arrival_books_same_side']) for p in period_rows))
    margin_coverage={}
    for label, lo, hi in (('0_to_5',0,5),('6_to_15',6,15),('16_or_more',16,float('inf'))):
        group=[p for row in rows for p in row['periods'] if lo<=p['score_margin']<=hi]
        margin_coverage[label]=dict(audited=len(group),signal_books=sum(bool(p['signal_books']) for p in group),
                                    arrival_books_same_side=sum(bool(p['arrival_books_same_side']) for p in group))
    record(args.output,dict(counts=counts,periods=periods,margin_coverage=margin_coverage,rows=rows,
                           frozen_policy_sha256=digest(args.lock.read_bytes()),
                           source_sha256={key:digest(getattr(args,key).read_bytes())
                                          for key in ('predictions','boundaries','pregame_quotes')},
                           trading_metrics=None,orders_submitted=0))
    print(counts)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('design','protocol','lock','archive','predictions','boundaries','summaries','hours','pregame_quotes','output'):
        parser.add_argument(key,type=Path)
    audit(parser.parse_args())
