"""Score all archived entry signals, including orders that never filled."""
import argparse
import math
from collections import Counter
from decimal import Decimal as D
from pathlib import Path

from scipy.special import expit,logit

from nba_earlier_execution_audit import earlier_inputs,evidence
from nba_executable_entry_candidate import candidate,checked_books
from nba_games import parse_time
from study_sources import digest,record

MODEL_WEIGHT=.5


def shrink(events,contracts,policy):
    latest={}
    output=[]
    priority={'book':0,'checkpoint':1,'settlement':2}
    for event in sorted(events,key=lambda e:(parse_time(e['at']),priority[e['kind']],e['id'])):
        kind=event['kind']
        if kind=='book':
            latest[event['token']]=event
        elif kind=='checkpoint':
            books,reason=checked_books(latest,event,contracts[event['game_id']],policy,False)
            if reason:
                # Candidate applies its normal quotation rejection before reading prices.
                output.append(event)
                continue
            side='home' if 'home' in books else 'away'
            raw=books[side]
            mid=(float(raw['bids'][-1][0])+float(raw['asks'][0][0]))/2
            home_mid=mid if side=='home' else 1-mid
            p=min(max(event['entry_p_home'],1e-12),1-1e-12)
            anchored=float(expit(logit(home_mid)+MODEL_WEIGHT*(logit(p)-logit(home_mid))))
            event={k:v for k,v in event.items() if k!='entry_p_home'}
            event['prices']=dict(raw_market=home_mid,market_plus_score_time=anchored)
        output.append(event)
    return output


def score(rows,field):
    if not rows:
        return None
    counts=Counter(r['game_id'] for r in rows)
    total=len(counts)
    losses=brier=average=wins=0.
    for r in rows:
        p=min(max(float(r[field]),1e-12),1-1e-12)
        y=r['payout']
        w=1/counts[r['game_id']]
        losses-=w*math.log(p if y else 1-p)
        brier+=w*(p-y)**2
        average+=w*p
        wins+=w*y
    return dict(games=total,signals=len(rows),log_loss=losses/total,brier=brier/total,
                mean_probability=average/total,payout_frequency=wins/total)


def audit(result,events,contracts,policy):
    observations={e['id']:e for e in events}
    payouts={e['game_id']:e['payout'] for e in events if e['kind']=='settlement'}
    signals={e['event_id']:e for e in result['journal'] if e['kind']=='signal'}
    rows=evidence(result,events,contracts,policy['max_snapshot_depth_fraction'],
                  policy['entry_min_edge'],policy['book_max_age_seconds'])
    for row in rows:
        signal=signals[row['order_id']]
        token=signal['token']
        book=observations[signal['signal_book_id']]
        if book['token']!=token or book['game_id']!=row['game_id']:
            raise ValueError('Signal benchmark is on the wrong outcome token')
        row.update(model_probability=str(D(signal['limit'])+D(policy['entry_min_edge'])),
                   same_side_market_mid=str((D(str(book['bids'][-1][0]))+D(str(book['asks'][0][0])))/2),
                   payout=int(D(payouts[row['game_id']][token])),
                   outcome_side='home' if token==contracts[row['game_id']]['tokens']['home'] else 'away')
    return dict(rows=rows,groups={name:{field:score(group,field) for field in
                 ('model_probability','same_side_market_mid')} for name,group in
                 (('all',rows),('filled',[r for r in rows if r['status']=='fill']),
                  ('unfilled',[r for r in rows if r['status']=='unfilled']))})


def study(args):
    contracts,events,points,base,model=earlier_inputs(args,later_replay=args.later_replay)
    policy={**base,'execution_delay_seconds':3,'max_snapshot_depth_fraction':'0.10'}
    anchored_events=shrink(events,contracts,policy)
    arms={}
    for label,stream,mode in (('event_model',events,'market'),
                              ('market_shrinkage',anchored_events,'all_periods')):
        result=candidate(stream,contracts,policy,mode,False)
        arms[label]=dict(**audit(result,stream,contracts,policy),
                         **{k:result[k] for k in ('signals','fills','filled_winners','net_profit','fees','fill_rate')})
    anchored={r['id']:r['prices'] for r in anchored_events if 'prices' in r}
    same_signals=[]
    for r in arms['event_model']['rows']:
        point=anchored[r['order_id']]
        delta=logit(point['market_plus_score_time'])-logit(point['raw_market'])
        signed=delta if r['outcome_side']=='home' else -delta
        p=float(expit(logit(float(r['same_side_market_mid']))+signed))
        same_signals.append({**r,'market_shrinkage':p})
    paired={name:score(same_signals,name) for name in
            ('model_probability','same_side_market_mid','market_shrinkage')}
    scope=('Retrospective replication on previously explored later dates' if args.later_replay
           else 'Previously explored early games; fixed illustrative weight, no selection')
    record(args.out,dict(scope=scope,
                         games=len(contracts),checkpoints=len(points),weight=MODEL_WEIGHT,
                         cohort_dates=sorted({r['date'] for r in points}),
                         model_sha256=digest(model.read_bytes()),policy=policy,arms=arms,
                         common_original_signal_scores=paired,common_original_signal_rows=same_signals,
                         selected_parameters=None,orders_submitted=0))
    for label,result in arms.items():
        print(label,result['groups'],result['fills'],result['net_profit'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('archive','protocol','excluded','out'):
        p.add_argument(name,type=Path)
    p.add_argument('--later-replay',action='store_true',help='Reuse the previously explored comparison dates')
    study(p.parse_args())
