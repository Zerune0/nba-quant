"""Extend original frozen pregame forecasts and score their matched native books."""
import argparse
import csv
import gzip
import json
from collections import Counter
from pathlib import Path

from nba_games import parse_time
from study_market_data import SPEC
from study_sources import digest, record


def read(path):
    return json.loads(path.read_bytes())


def merge(old,new,archive,features):
    def link(target,path):
        target.parent.mkdir(parents=True,exist_ok=True)
        target.symlink_to(path.resolve())

    schedule='schedule/games.json'
    seasons=read(old/schedule)
    current=read(new/schedule)
    independent={g['game_id']:g for g in read(archive/'independent-finals.json')['games']}
    gaps=[]
    recent=[]
    for game in current['games']:
        g=independent.get(game['game_id'])
        if g:
            if (any(game[k]!=g[k] for k in ('home','away','date'))
                    or parse_time(game['start_utc'])!=parse_time(g['start_utc'])
                    or (game['status']=='final' and any(game[k]!=g[k] for k in ('home_score','away_score')))):
                gaps.append(dict(game_id=game['game_id'],reason='schedule_and_independent_final_disagree'))
            else:
                game={**game,**g}
        recent.append(game)
    assets=[a for a in seasons['assets'] if a['season']!=2027]+current['assets']
    for asset in assets:
        name='schedule/raw/'+asset['file']
        link(features/name,(new if asset['season']==2027 else old)/name)
    record(features/schedule,{**seasons,'assets':assets,'games':[g for g in seasons['games'] if g['season']!=2027]+recent})
    previous,current=read(old/'players/manifest.json'),read(new/'players/manifest.json')
    boxes=[r for r in previous['files'] if r['season']!=2027]+current['files']
    for box in boxes:
        name='players/'+box['name']
        link(features/name,(new if box['season']==2027 else old)/name)
    record(features/'players/manifest.json',{**previous,'files':boxes})
    return gaps


def forecasts(old,new,archive,frozen,original,out,spec):
    from threadpoolctl import threadpool_limits
    from nba_study import build, calibrated, load_frozen, predict, write_table

    config=read(spec)
    end=config['last_date']
    independent={g['game_id']:g for g in read(archive/'independent-finals.json')['games']}
    lock=read(frozen/'lock.json')
    if max(lock['training']['last'],lock['calibration']['last'])>=config['first_date']:
        raise ValueError('Frozen model reaches scored dates')
    gaps=merge(old,new,archive,out/'features')
    all_games=[g for g in read(out/'features/schedule/games.json')['games'] if g['game_id'] in independent
        and g['status']=='final' and all(g[k]==independent[g['game_id']][k]
                                        for k in ('date','home','away','home_score','away_score'))
        and parse_time(g['start_utc'])==parse_time(independent[g['game_id']]['start_utc'])]
    record(archive/'schedule/games.json',dict(games=all_games))
    with gzip.open(original,'rt') as handle:
        past=list(csv.DictReader(handle))
    old_end=max(r['date'] for r in past)
    mapped={r['game_id']:r for r in past if r['game_id'] in independent}
    with threadpool_limits(limits=1):
        model=load_frozen(old,frozen)
        rows=[r for r in build(out/'features',end) if r['game_id'] in independent and r['date']>old_end]
        p=calibrated(model['scale'],predict(rows,*model['models'][model['winner']])) if rows else []
    for r,prob in zip(rows,p,strict=True):
        mapped[r['game_id']]=dict(game_id=r['game_id'],date=r['date'],home=r['home'],away=r['away'],
                                 result=r['result'],selected_platt=float(prob))
    write_table(out/'predictions.csv.gz',[{k:r[k] for k in ('game_id','date','home','away','result','selected_platt')}
                 for _,r in sorted(mapped.items())])
    record(out/'forecast-receipt.json',dict(frozen_lock_sha256=digest((frozen/'lock.json').read_bytes()),
        original_predictions_sha256=digest(original.read_bytes()),last_original_date=old_end,
        unchanged_original_forecasts=len(mapped)-len(rows),new_historical_forecasts=len(rows),schedule_exclusions=gaps))


def score(archive,predictions,out,minimum):
    import math
    from nba_paper import extraction, strategy

    spec=read(SPEC)
    raw,checked,gaps=extraction(archive,predictions)
    quotes=[q for q in raw if q['settled_at'] and q['payout'] in (0.,1.)]
    main=strategy(quotes,*spec['primary'],starting=spec['starting_cash'])
    indexed={(q['game_id'],q['token'],q['received']):q for q in quotes}
    by_game={}
    for q in quotes:
        if q['timing']!=spec['primary'][0]:
            continue
        # Earliest eligible quote frozen by the same execution window, regardless of outcome.
        by_game.setdefault(q['game_id'],q)
    signals=set()
    for q in quotes:
        if q['timing']==spec['primary'][0]:
            cost=(q['asks'][0][0]+spec['primary'][4])*(1+spec['primary'][3])
            if cost<1 and q['p']-cost>=spec['primary'][1]:
                signals.add(q['game_id'])
    paired=[]
    for q in by_game.values():
        paired.append(dict(game_id=q['game_id'],date=q['date'],team=q['team'],settlement=q['payout'],
            model=q['p'],market=(q['bid']+q['asks'][0][0])/2,quote_at=q['received'],
            source_file=q['source_file'],row_ordinal=q['row_ordinal']))
    def metric(rows,field):
        y=[r['settlement'] for r in rows]
        p=[r[field] for r in rows]
        return dict(n=len(y),accuracy=sum((a>=.5)==bool(b) for a,b in zip(p,y,strict=True))/len(y),
            log_loss=-sum(math.log(max(1e-15,a if b else 1-a)) for a,b in zip(p,y,strict=True))/len(y),
            brier=sum((a-b)**2 for a,b in zip(p,y,strict=True))/len(y),average_prob=sum(p)/len(p),
            actual_wins=sum(y))
    settlements={r['game_id']:r['payout'] for r in main['ledger'] if r['kind']=='local_settlement'}
    pieces=[]
    for r in main['ledger']:
        if r['kind']!='local_fill':
            continue
        q=indexed[r['game_id'],r['token'],r['time']]
        shares=r['shares']
        ask=sum(f['ask']*f['shares'] for f in r['fills'])
        slip=sum((f['price_after_slip']-f['ask'])*f['shares'] for f in r['fills'])
        fee=sum(f['fee'] for f in r['fills'])
        y=settlements[r['game_id']]
        expected=shares*r['prob']-ask-slip-fee
        error=shares*(y-r['prob'])
        pnl=shares*y-r['cost']
        if abs(pnl-expected-error)>1e-9:
            raise ValueError('Trade attribution does not reconcile')
        pieces.append(dict(game_id=r['game_id'],team=q['team'],at=r['time'],p_model=r['prob'],result=y,shares=shares,
            book_buy_cost=ask,slippage=slip,fees=fee,model_expected_net=expected,outcome_deviation=error,net_profit=pnl,
            market=(q['bid']+q['asks'][0][0])/2,source_file=q['source_file'],row_ordinal=q['row_ordinal']))
    attribution={k:sum(r[k] for r in pieces) for k in (
        'book_buy_cost','slippage','fees','model_expected_net','outcome_deviation','net_profit')}
    if main['profit'] is not None and abs(attribution['net_profit']-main['profit'])>1e-8:
        raise ValueError('Portfolio attribution does not reconcile')
    fills=[dict(settlement=r['result'],model=r['p_model'],market=r['market']) for r in pieces]
    finalists=read(archive/'independent-finals.json')
    no_primary=sorted({g['game_id'] for g in finalists['games']}-set(by_game))
    result=dict(qualified_minimum=len(by_game)>=minimum,minimum_games=minimum,independent_final_games=len(finalists['games']),
        covered_any_window=len({q['game_id'] for q in quotes}),covered_primary_games=len(by_game),
        primary_signal_games=len(signals),simulated_fills=len(pieces),gross_before_cost=attribution['net_profit']+attribution['slippage']+attribution['fees'],
        scenario={k:v for k,v in main.items() if k!='ledger'},attribution=attribution,
        scores={m:metric(paired,m) for m in ('model','market')} if paired else {},
        filled_scores={m:metric(fills,m) for m in ('model','market')} if fills else {},
        games_without_primary_book=no_primary,unverified_contract_games=sorted({q['game_id'] for q in raw if not q['settled_at']}),
        acquisition_gaps=finalists['gaps'],metadata_exclusions=gaps,book_filters=checked,orders_submitted=0,
        original_protocol_sha256=digest(SPEC.read_bytes()),prediction_sha256=digest(predictions.read_bytes()))
    record(out/'results.json',result)
    record(out/'matched-games.json',paired)
    record(out/'trades.json',pieces)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    cmds=p.add_subparsers(dest='mode',required=True)
    for mode,names in [('forecast',('old','new','archive','frozen','original','out','spec')),
                       ('score',('archive','predictions','out','spec'))]:
        s=cmds.add_parser(mode)
        for name in names:
            s.add_argument(name,type=Path)
    a=p.parse_args()
    if a.mode=='forecast':
        forecasts(a.old,a.new,a.archive,a.frozen,a.original,a.out,a.spec)
    else:
        score(a.archive,a.predictions,a.out,read(a.spec)['minimum_independent_games'])
