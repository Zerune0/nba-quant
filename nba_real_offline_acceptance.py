"""Verify archived native books, re-infer probabilities and exercise process recovery."""
import argparse
import json
import sqlite3
import subprocess
import sys
from collections import defaultdict
from datetime import timedelta
from importlib.metadata import version
from pathlib import Path

import numpy as np
from scipy.special import expit,logit

from nba_games import parse_time
from nba_paper import contracts
from nba_period_books import scan
from nba_period_compare import prepare,read
from nba_period_history import boundaries
from nba_result_snapshot import finals
from nba_score_time_execution_study import event_inputs
from study_sources import digest,record

ROOT=Path(__file__).resolve().parent
GAMES={'401909286','401909897'}


def verified_books(archive, source, points, *, predictions=None, book_archive=None):
    asset_map,_=contracts(archive,predictions or archive/'prior.csv.gz')
    checkpoints={r['game_id']:{q['period']:q for q in r.get('checkpoints',[])} for r in source[-1]}
    windows=defaultdict(lambda:defaultdict(list))
    for gid,q in points:
        point=checkpoints[gid][q]
        when=parse_time(point['source_at'])
        lo=when-timedelta(seconds=15)
        hi=min(when+timedelta(seconds=33),parse_time(point['next_period_source_at'])-timedelta(milliseconds=1))
        for hour in {lo.strftime('%Y-%m-%dT%H'),hi.strftime('%Y-%m-%dT%H')}:
            windows[hour][gid].append((q,lo,hi))
    book_archive=book_archive or archive/'books'
    receipt=read(book_archive/'receipt.json')
    hours={h['hour']:h for h in receipt['hours']}
    cache=book_archive/'cache'
    rebuilt=defaultdict(list)
    evidence=[]
    for hour,ranges in sorted(windows.items()):
        receipt_hour=hours[hour]
        if receipt_hour['gaps'] or not receipt_hour['evidence']:
            raise ValueError('Incomplete native archive hour')
        path=cache/f'{hour}.manifest.json'
        if not path.exists():
            path=archive/'market-books'/path.name
        published={r['file']:r for r in read(path)['files']}
        for file in receipt_hour['evidence']:
            name=file['name']
            spec=published[name]
            if spec['sha256']!=file['sha256']:
                raise ValueError('Archive receipt and manifest disagree')
            raw=cache/name
            if not raw.exists():
                raw=archive/'market-books'/name
            for row in scan(raw,spec,asset_map,ranges):
                rebuilt[row['game_id'],row['period']].append(row)
            evidence.append(file)
    for key in points:
        order=lambda r:(r['file'],r['ordinal'])
        if json.dumps(sorted(rebuilt[key],key=order),sort_keys=True)!=json.dumps(sorted(source[3][key],key=order),sort_keys=True):
            raise ValueError(f'Native re-extraction differs from receipt {key}')
    return rebuilt,evidence


def forecast_inputs(archive, forecast_path, protocol):
    source=prepare(archive,archive/'prior.csv.gz',archive/'boundaries.json',archive/'books/hours',
                   archive/'pregame-quotes.json')
    saved=read(forecast_path)
    folds={r['at']:r for r in saved['folds']}
    rows=[r for r in saved['predictions'] if r['game_id'] in GAMES]
    points={(r['game_id'],r['period']) for r in rows}
    if len(points)!=6 or {r['game_id'] for r in rows}!=GAMES:
        raise ValueError('Real acceptance case set changed')
    books,evidence=verified_books(archive,source,points)
    registered={r['game_id']:r for r in source[-1]}
    used_sources={}
    for r in rows:
        gid,q,day=r['game_id'],r['period'],r['date']
        rep=archive/'finals'/day/'receipt.json'
        game,=[g for g in finals(rep)['games'] if g['game_id']==gid]
        raw=(archive/'summaries'/f'{gid}.json').read_bytes()
        ref=registered[gid]
        if digest(raw)!=ref['sha256'] or boundaries(json.loads(raw),game)!=ref['checkpoints']:
            raise ValueError('ESPN source, final and boundary do not reconcile')
        point=next(x for x in ref['checkpoints'] if x['period']==q)
        at=parse_time(point['source_at'])+timedelta(seconds=protocol['source_latency_seconds'])
        book,=[b for b in books[gid,q] if b['file']==r['book_file'] and b['ordinal']==r['book_ordinal']]
        if not book['valid'] or not parse_time(book['at'])<at:
            raise ValueError('Invalid contemporaneous probability anchor')
        mid=(book['bids'][-1][0]+book['asks'][0][0])/2
        home=source[0][gid]['home']
        market=mid if book['token']==home['token'] else 1-mid
        if abs(market-r['p_market'])>1e-12 or int(home['payout'])!=int(game['home_score']>game['away_score']):
            raise ValueError('Market probability or independent result disagrees')
        fit=folds[day]
        if fit['train_through']>=day:
            raise ValueError('Model was not frozen by the game date')
        params=fit['parameters']['market_plus_score_time']
        remaining=(4-q)*720
        x=np.array([(point['score'][0]-point['score'][1])/np.sqrt(remaining/60),remaining/2160])
        probability=float(expit(logit(market)+((x-params['mean'])/params['scale'])@params['coefficients']))
        if abs(probability-r['predictions']['market_plus_score_time'])>1e-12:
            raise ValueError('Re-inferred probability differs from walk-forward receipt')
        r['p_market']=market
        r['predictions']={'raw_market':market,'market_plus_score_time':probability}
        used_sources[gid]=dict(espn_summary_sha256=digest(raw),final_receipt_sha256=digest(rep.read_bytes()))
    inputs=(*source[:3],books,source[-1])
    return rows,inputs,evidence,used_sources


def counts(out):
    with sqlite3.connect(out/'ledger.sqlite3') as db:
        return {n:db.execute(f'SELECT COUNT(*) FROM {n}').fetchone()[0] for n in ('runs','ledger')}


def acceptance(args):
    exp=ROOT/'experiments/period-entry-exit-ablation'
    protocol=read(ROOT/'experiments/period-historical-execution/protocol.json')
    path=exp/'market-calibration-ablation.json'
    rows,source,evidence,espn=forecast_inputs(args.archive,path,protocol)
    rules=Path(protocol['intraday_rules'])
    contracts_,events,_=event_inputs(rows,source,args.archive/'summaries',protocol,read(rules))
    for row in events:
        if row['kind']=='checkpoint':
            row['exit_p_home']=row['prices']['market_plus_score_time']
    args.out.mkdir(parents=True,exist_ok=False)
    fixture=args.out/'real-input.json'
    record(fixture,dict(scope='Real historical engineering acceptance; cases selected after research replay',
        protocol_sha256=digest(rules.read_bytes()),contracts=contracts_,events=events,planned_games=sorted(contracts_),
        evaluated_through=max(e['at'] for e in events)))
    ledger=args.out/'work'
    base=[sys.executable,str(ROOT/'nba_offline_portfolio.py'),'--fixture',str(fixture),'--out',str(ledger)]

    def interrupt(point):
        completed=subprocess.run(base+['--interrupt-at',point],capture_output=True,text=True)
        if completed.returncode!=75:
            raise RuntimeError(f'Expected hard stop at {point}: {completed.stderr}')
        return counts(ledger)

    before=interrupt('before_commit')
    after=interrupt('after_commit')
    if before!={'runs':0,'ledger':0} or after['runs']!=1 or after['ledger']==0 or list(ledger.glob('*.json')):
        raise ValueError('Interrupted transaction or missing-output checkpoint is wrong')
    resumed=json.loads(subprocess.check_output(base,text=True))
    repeat=json.loads(subprocess.check_output(base,text=True))
    report=read(ledger/(resumed['run_id']+'.json'))
    if (resumed!=repeat or resumed['status']!='already_committed' or counts(ledger)!=after
            or report['portfolio']['counts'].get('buy_fills')!=1
            or report['orders_submitted'] or report['portfolio']['pending_positions']):
        raise ValueError('Real end-to-end replay did not pass')
    record(args.out/'acceptance.json',dict(python=sys.version.split()[0],
        dependencies={n:version(n) for n in ('numpy','scipy','scikit-learn','joblib','pyarrow','threadpoolctl')},
        archive_evidence=evidence,sports_sources=espn,predictions=rows,
        before_commit=before,after_commit=after,recovery=resumed,repeat=repeat,result=report))
    print(f"PASS: {len(rows)} predictions; {after['ledger']} journal rows; cash {resumed['ending_cash']}")


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    acceptance(parser.parse_args())
