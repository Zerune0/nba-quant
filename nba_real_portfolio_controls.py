"""Replay existing real exit and capital-limit cases through the unified offline entry."""
import argparse
from datetime import timedelta
from decimal import Decimal as D
from pathlib import Path
import subprocess
import sys
import json

from nba_games import parse_time
from nba_paper import extraction,strategy
from nba_period_compare import observations,prepare,read
from nba_real_offline_acceptance import verified_books
from study_market_data import SPEC
from study_sources import digest,record

ROOT=Path(__file__).resolve().parent
EXIT_GAMES={'401910028','401910079','401910084','401910086','401937116'}
RISK_GAMES={'401937114','401937115','401937116','401937108','401937107'}


def control_doc(args):
    a,h=args.archive,args.history
    rules=ROOT/'experiments/portfolio-forward/protocol.json'
    spec=read(rules)
    proto=read(ROOT/'experiments/period-historical-execution/protocol.json')
    inputs=prepare(a,args.predictions,h/'boundaries-v2.json',h/'books/hours',h/'pregame-quotes.json')
    settled,priors,_,_,periods=inputs
    reference=read(ROOT/'experiments/period-historical-execution/results.json')['expanded_coverage_delay_scenarios']['5']['combined']
    originals={r['game_id']:r for r in reference['journal'] if r['kind']=='opening_fill'}
    selected=EXIT_GAMES|RISK_GAMES
    available={r['game_id']:r for r in periods if r['game_id'] in selected}
    points={(gid,q['period']) for gid in selected if gid in settled
            for q in available[gid].get('checkpoints',[]) if inputs[3][gid,q['period']]}
    books,evidence=verified_books(a,inputs,points,predictions=args.predictions,book_archive=h/'books')
    raw_pregame,_,_=extraction(a,args.predictions)
    market_policy=read(SPEC)
    seed_games=selected.intersection(originals)
    p=strategy([q for q in raw_pregame if q['game_id'] in seed_games and q['settled_at']],
               *market_policy['primary'],starting=market_policy['starting_cash'])
    doc=dict(scope='Real archived engineering controls selected from prior replay',
             protocol_sha256=digest(rules.read_bytes()),contracts={},events=[],planned_games=sorted(selected))
    seed_receipt={}
    for r in p['ledger']:
        if r['kind']!='local_fill':
            continue
        gid=r['game_id']
        archived=originals[gid]
        if (r['token']!=archived['token'] or r['time']!=archived['at']
                or abs(D(str(r['cost']))-D(archived['cost']))>D('1e-10')
                or abs(D(str(r['shares']))-D(archived['shares']))>D('1e-10')):
            raise ValueError(f'Opening no longer matches frozen original receipt {gid}')
        fees=sum(D(str(x['fee'])) for x in r['fills'])
        gross=sum(D(str(x['price_after_slip']))*D(str(x['shares'])) for x in r['fills'])
        if abs(fees-D(archived['fees']))>D('1e-10') or abs(gross+fees-D(archived['cost']))>D('1e-10'):
            raise ValueError(f'Original opening fee or cost failed level reconciliation {gid}')
        doc['events'].append(dict(kind='opening_fill',id=f'{gid}:opening',game_id=gid,at=r['time'],
            token=r['token'],shares=archived['shares'],cost=archived['cost'],fees=archived['fees']))
        quote,=[q for q in raw_pregame if q['game_id']==gid and q['received']==r['time'] and q['token']==r['token']]
        seed_receipt[gid]=dict(source_file=quote['source_file'],row_ordinal=quote['row_ordinal'],fill=r)
    if set(seed_receipt)!=seed_games:
        raise ValueError('Missing archived pregame openings')
    used_books=set()
    model=read(ROOT/proto['checkpoint_model'])
    for gid in sorted(selected):
        row=available[gid]
        contract=settled[gid]
        doc['contracts'][gid]=dict(tokens={s:x['token'] for s,x in contract.items()},fee_rate=proto['fee_rate_scenario'])
        close=contract['home']['settled_at']
        doc['events'].append(dict(kind='settlement',id=f'{gid}:settlement',game_id=gid,at=close,
                                  payout={t['token']:str(t['payout']) for t in contract.values()}))
        probs=observations(gid,h/'summaries'/f'{gid}.json',row,model,priors[gid])
        for q in row['checkpoints']:
            period=q['period']
            at=parse_time(q['source_at'])+timedelta(seconds=proto['source_latency_seconds'])
            end=min(at+timedelta(seconds=spec['execution_delay_seconds']+spec['execution_max_wait_seconds']),
                    parse_time(q['next_period_source_at'])-timedelta(milliseconds=1))
            doc['events'].append(dict(kind='checkpoint',id=f'{gid}:q{period}',game_id=gid,period=period,
                 at=at.isoformat(),exit_p_home=probs[period],entry_p_home=probs[period]))
            for b in books[gid,period]:
                stamp=parse_time(b['at'])
                key=f"{b['file']}:{b['ordinal']}"
                if stamp==at or stamp>end or stamp>=parse_time(close) or key in used_books:
                    continue
                used_books.add(key)
                valid=b['valid']
                doc['events'].append(dict(kind='book',id=key,game_id=gid,at=b['at'],source_at=b['source_at'],
                    token=b['token'],open=valid,bids=b['bids'] if valid else [],asks=b['asks'] if valid else []))
    doc['evaluated_through']=max(r['at'] for r in doc['events'])
    return doc,evidence,seed_receipt,reference['counts']


def run_controls(args):
    doc,evidence,seeds,prior_counts=control_doc(args)
    args.out.mkdir(parents=True,exist_ok=False)
    fixture=args.out/'real-controls-input.json'
    record(fixture,doc)
    work=args.out/'ledger'
    cmd=[sys.executable,str(ROOT/'nba_offline_portfolio.py'),'--fixture',str(fixture),'--out',str(work)]
    first=json.loads(subprocess.check_output(cmd,text=True))
    second=json.loads(subprocess.check_output(cmd,text=True))
    result=read(work/(first['run_id']+'.json'))
    orders=result['portfolio']['journal']
    if (first['status'],second['status'],first['ledger_rows'],first['ending_cash'],first['run_id'])!=(
        'committed','already_committed',second['ledger_rows'],second['ending_cash'],second['run_id']):
        raise ValueError('Restart ledger did not reproduce')
    counts=result['portfolio']['counts']
    gaps=[]
    for name,count in (('intraday_exit',counts.get('sell_fills',0)),('partial_fill',counts.get('partial_orders',0)),
                       ('capital_limit_rejection',sum(r.get('reason')=='risk_cap' for r in orders))):
        if not count:
            gaps.append(name)
    record(args.out/'acceptance.json',dict(first=first,restart=second,archive_evidence=evidence,
          pregame_opening_evidence=seeds,prior_cohort_execution_counts=prior_counts,
          no_observed_real_case=gaps,result=result))
    print(counts,gaps,result['reconciliation'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('archive','history','predictions','out'):
        p.add_argument(name,type=Path)
    run_controls(p.parse_args())
