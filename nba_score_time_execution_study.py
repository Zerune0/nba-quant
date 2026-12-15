"""Score earlier walk-forward probabilities and replay entry-only execution costs."""
import argparse
from datetime import timedelta
from decimal import Decimal
from pathlib import Path

from nba_early_market_features import FIRST,LAST,evaluate
from nba_games import parse_time
from nba_period_compare import observations,prepare,read
from nba_portfolio_forward import run
from study_sources import digest,record

PREDICTORS=('raw_market','market_plus_score_time','frozen_anchor')


def score_groups(rows):
    groups={'all':rows}
    for period in (1,2,3):
        groups[f'Q{period}']=[r for r in rows if r['period']==period]
    for name,lo,hi in (('0_to_5',0,5),('6_to_15',6,15),('16_or_more',16,1000)):
        groups[name]=[r for r in rows if lo<=abs(r['score'][0]-r['score'][1])<=hi]
    return {name:{model:evaluate(group,model) for model in PREDICTORS} for name,group in groups.items()}


def event_inputs(rows, inputs, summaries, protocol, policy):
    contracts,priors,_,books,boundaries=inputs
    states={r['game_id']:r for r in boundaries}
    model=read(Path(protocol['checkpoint_model']))
    delay=timedelta(seconds=protocol['source_latency_seconds'])
    allowance=timedelta(seconds=policy['execution_delay_seconds']+policy['execution_max_wait_seconds'])
    events=[]
    definitions={}
    existing_books=set()
    raw={}
    accepted=[]
    for row in rows:
        gid,q=row['game_id'],row['period']
        if not FIRST<=row['date']<=LAST or gid not in states:
            raise ValueError('Out-of-scope earlier checkpoint')
        sides=contracts[gid]
        if 'entry_p_home' not in row and gid not in raw:
            raw[gid]=observations(gid,summaries/f'{gid}.json',states[gid],model,priors[gid])
        point=next(p for p in states[gid]['checkpoints'] if p['period']==q)
        at=parse_time(point['source_at'])+delay
        close=parse_time(sides['home']['settled_at'])
        cutoff=min(at+allowance,parse_time(point['next_period_source_at'])-timedelta(milliseconds=1))
        if gid not in definitions:
            definitions[gid]=dict(tokens={side:r['token'] for side,r in sides.items()},fee_rate=protocol['fee_rate_scenario'])
            events.append(dict(id=f'{gid}:settlement',kind='settlement',game_id=gid,at=close.isoformat(),
                               payout={r['token']:str(r['payout']) for r in sides.values()}))
        event=dict(id=f'{gid}:q{q}',kind='checkpoint',game_id=gid,at=at.isoformat(),period=q)
        if 'entry_p_home' in row:
            event['entry_p_home']=row['entry_p_home']
        else:
            p=row['predictions']
            p['frozen_anchor']=.25*raw[gid][q]+.75*row['p_market']
            event['prices']=p
        events.append(event)
        for book in books.get((gid,q),[]):
            stamp=parse_time(book['at'])
            if stamp==at or stamp>cutoff or stamp>=close:
                continue
            bid=f"{book['file']}:{book['ordinal']}"
            if bid in existing_books:
                continue
            existing_books.add(bid)
            valid=book['valid']
            events.append(dict(id=bid,kind='book',game_id=gid,at=book['at'],source_at=book['source_at'],
                               open=valid,token=book['token'],bids=book['bids'] if valid else [],
                               asks=book['asks'] if valid else []))
        accepted.append(row)
    return definitions,events,accepted


def execution(events,contracts,policy,model):
    stream=[{**row,'p_home':row['prices'][model]} if row['kind']=='checkpoint' else row for row in events]
    report=run(dict(mode='historical_period_replay',events=stream,planned_games=sorted(contracts),contracts=contracts,
                    evaluated_through=max(r['at'] for r in events)),policy)
    fills=[r for r in report['journal'] if r['kind']=='fill']
    cost=sum((Decimal(r['gross'])+Decimal(r['fees']) for r in fills),Decimal(0))
    paid=[r for r in report['journal'] if r['kind']=='settlement']
    if len(paid)!=len(fills):
        raise ValueError('Entry-only replay did not settle')
    return dict(signals=report['counts'].get('orders',0),fills=len(fills),
                filled_winners=sum(Decimal(r['payout'])==1 for r in paid),fill_rate=report['fill_rate'],
                fees=report['fees'],net_profit=report['net_profit'],stake_used=str(cost),
                return_on_stake=str(Decimal(report['net_profit'])/cost) if cost else None,
                max_realized_drawdown=report['max_realized_drawdown'],journal=report['journal'])


def study(args):
    artifact=read(args.forecasts)
    rows=artifact['predictions']
    fit_dates={x['at']:x['train_through'] for x in artifact['folds']}
    if not rows or any(fit_dates[r['date']]>=r['date'] for r in rows):
        raise ValueError('Non-forward checkpoint predictions')
    proto=read(args.protocol)
    policy={**read(Path(proto['intraday_rules'])),'allow_intraday_sell':False,'entry_market_weight':'0'}
    a=args.archive
    source=prepare(a,a/'prior.csv.gz',a/'boundaries.json',a/'books/hours',a/'pregame-quotes.json')
    contracts,events,accepted=event_inputs(rows,source,a/'summaries',proto,policy)
    result=dict(scope='Exploratory earlier development only; isolated intraday buys, no pregame positions',
                forecast_sha256=digest(args.forecasts.read_bytes()),orders_submitted=0,
                scores=score_groups(accepted),execution={m:execution(events,contracts,policy,m) for m in PREDICTORS})
    record(args.out,result)
    print({k:{m:{x:round(v[x],4) for x in ('accuracy','log_loss')}|{'n':v['games']}
              for m,v in models.items() if v} for k,models in result['scores'].items()})
    print({m:{k:v for k,v in x.items() if k!='journal'} for m,x in result['execution'].items()})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('forecasts','protocol','archive','out'):
        parser.add_argument(name,type=Path)
    study(parser.parse_args())
