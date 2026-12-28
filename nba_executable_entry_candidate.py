"""Offline research candidate using same-token estimates and native IOC execution."""
import argparse
from collections import Counter
from datetime import timedelta
from decimal import Decimal as D
from pathlib import Path

from scipy.special import expit, logit

from nba_games import parse_time
from nba_period_compare import prepare,read
from nba_portfolio_forward import levels,unit_fee
from nba_score_time_execution_study import event_inputs,execution
from study_sources import digest,record

MAX_SKEW = timedelta(seconds=2)
MAX_COMPLEMENT_GAP = D('.02')


def checked_books(books, checkpoint, contract, policy, paired_only):
    now=parse_time(checkpoint['at'])
    age=timedelta(seconds=policy['book_max_age_seconds'])
    fresh={side:books[token] for side,token in contract['tokens'].items()
           if token in books and books[token]['open']
           and timedelta(0)<=now-parse_time(books[token]['source_at'])<=age
           and timedelta(0)<now-parse_time(books[token]['at'])<=age}
    if not fresh or (paired_only and len(fresh)!=2):
        return {},'missing_native_side'
    parsed={side:(levels(book['bids'],True)[0][0],levels(book['asks'],False)[0][0])
            for side,book in fresh.items()}
    midpoint={side:(bid+ask)/2 for side,(bid,ask) in parsed.items()}
    if len(fresh)==2:
        signed_times=[parse_time(b['at']) for b in fresh.values()]
        source_times=[parse_time(b['source_at']) for b in fresh.values()]
        if abs(signed_times[0]-signed_times[1])>MAX_SKEW or abs(source_times[0]-source_times[1])>MAX_SKEW:
            return {},'asynchronous_sides'
        if abs(sum(midpoint.values())-1)>MAX_COMPLEMENT_GAP:
            return {},'inconsistent_complement'
    return fresh,None


def qualify(books, checkpoint, contract, policy, mode, paired_only):
    fresh,reason=checked_books(books,checkpoint,contract,policy,paired_only)
    if reason:
        return None,reason
    parsed={side:(levels(book['bids'],True)[0][0],levels(book['asks'],False)[0][0])
            for side,book in fresh.items()}
    midpoint={side:(bid+ask)/2 for side,(bid,ask) in parsed.items()}
    prices=checkpoint.get('prices')
    absolute=checkpoint.get('entry_p_home')
    residual=0.
    if absolute is not None:
        absolute=D(str(absolute))
        if not absolute.is_finite() or not 0<=absolute<=1:
            raise ValueError('Invalid absolute entry probability')
    elif mode=='all_periods' or (mode=='q1_only' and checkpoint['period']==1):
        residual=float(logit(prices['market_plus_score_time'])-logit(prices['raw_market']))
    fee_rate=D(contract['fee_rate'])
    picks=[]
    for side,(_,ask) in parsed.items():
        signed=residual if side=='home' else -residual
        if absolute is None:
            fair=D(str(float(expit(logit(float(midpoint[side]))+signed))))
        else:
            fair=absolute if side=='home' else 1-absolute
        edge=fair-ask-unit_fee(ask,fee_rate)
        if edge>=D(checkpoint.get('research_entry_edge',policy['entry_min_edge']) if policy.get('research_dynamic_risk') else policy['entry_min_edge']):
            picks.append((edge,side,fair,ask,fresh[side]['id']))
    if not picks:
        return None,'insufficient_net_edge'
    edge,side,fair,ask,book=max(picks)
    # Retain the selected side's fair price and let the existing IOC enforce
    # its all-in limit against the ask depth if the order actually arrives.
    return dict(p_home=float(fair if side=='home' else 1-fair),side=side,
                edge=str(edge),signal_ask=str(ask),source_book=book),'eligible'


def candidate(events,contracts,policy,mode,paired_only):
    latest={}
    counts=Counter()
    stream=[]
    decisions={}
    priority={'book':0,'checkpoint':1,'settlement':2}
    for event in sorted(events,key=lambda r:(parse_time(r['at']),priority[r['kind']],r['id'])):
        if event['kind']=='book':
            latest[event['token']]=event
        elif event['kind']=='checkpoint':
            choice,reason=qualify(latest,event,contracts[event['game_id']],policy,mode,paired_only)
            counts[reason]+=1
            decisions[event['id']]=dict(reason=reason,choice=choice)
            if choice is None:
                continue
            event={**event,'prices':{'candidate':choice['p_home']}}
        stream.append(event)
    result=execution(stream,contracts,policy,'candidate')
    for row in result['journal']:
        if row['kind']=='signal':
            choice=decisions[row['event_id']]['choice']
            if row['token']!=contracts[row['game_id']]['tokens'][choice['side']] or row['signal_book_id']!=choice['source_book']:
                raise ValueError('Execution chose a side or book different from the validated decision')
    result['gates']=dict(counts)
    result['checkpoint_decisions']=decisions
    return result


def evaluate_fixture(fixture):
    arms={}
    for label,mode,paired in (('market_only','market',False),('score_time_all','all_periods',False),
                             ('score_time_q1','q1_only',False),('score_time_q1_paired','q1_only',True)):
        arms[label]=candidate(fixture['events'],fixture['contracts'],fixture['policy'],mode,paired)
    return arms


def study(args):
    source=read(args.forecasts)
    folds={f['at']:f['train_through'] for f in source['folds']}
    if any(folds[r['date']]>=r['date'] for r in source['predictions']):
        raise ValueError('Unexpected forecast overlap')
    proto=read(args.protocol)
    policy={**read(Path(proto['intraday_rules'])),'allow_intraday_sell':False,'entry_market_weight':'0'}
    a=args.archive
    inputs=prepare(a,a/'prior.csv.gz',a/'boundaries.json',a/'books/hours',a/'pregame-quotes.json')
    contracts,events,rows=event_inputs(source['predictions'],inputs,a/'summaries',proto,policy)
    arms=evaluate_fixture(dict(events=events,contracts=contracts,policy=policy))
    if args.fixture_out:
        # Two registered mechanical cases from the explored replay. Never use
        # this teaching fixture to estimate trading performance.
        selected={'401909286','401909897'}
        record(args.fixture_out,dict(scope='Offline mechanical fixture, selected after research replay',
            source='PendulumFlow v3.1 (CC BY-NC 4.0), ESPN boundaries, earlier walk-forward probabilities',
            forecast_sha256=digest(args.forecasts.read_bytes()),policy=policy,
            contracts={gid:contracts[gid] for gid in sorted(selected)},
            events=[e for e in events if e['game_id'] in selected]))
    record(args.out,dict(scope='Earlier development replay of isolated intraday entries',
        games=len(contracts),checkpoints=len(rows),clock_skew_limit_seconds=2,
        maximum_binary_midpoint_gap=str(MAX_COMPLEMENT_GAP),forecast_sha256=digest(args.forecasts.read_bytes()),
        protocol_sha256=digest(args.protocol.read_bytes()),policy=policy,arms=arms,orders_submitted=0))
    print({label:{k:v for k,v in r.items() if k not in ('journal','checkpoint_decisions')}
           for label,r in arms.items()})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest='mode',required=True)
    history=commands.add_parser('study')
    for name in ('forecasts','protocol','archive','out'):
        history.add_argument(name,type=Path)
    history.add_argument('--fixture-out',type=Path)
    replay=commands.add_parser('replay')
    replay.add_argument('fixture',type=Path)
    replay.add_argument('out',type=Path)
    args=parser.parse_args()
    if args.mode=='study':
        study(args)
    else:
        record(args.out,dict(scope='Mechanical verification only',orders_submitted=0,
                            fixture_sha256=digest(args.fixture.read_bytes()),arms=evaluate_fixture(read(args.fixture))))
