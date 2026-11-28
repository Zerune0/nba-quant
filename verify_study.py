"""Independently reconstruct losses from saved predictions and check locked replay files."""
import argparse
import csv
import gzip
import json
import math
from collections import defaultdict
from pathlib import Path

from study_sources import digest, record


def close(a,b,tolerance=1e-12):
    if not math.isclose(a,b,abs_tol=tolerance,rel_tol=0):
        raise ValueError(f'Score mismatch: {a} vs {b}')


def independent(rows, column):
    clipped=[(max(1e-12,min(1-1e-12,float(r[column]))),int(r['result'])) for r in rows]
    n=len(clipped)
    return dict(n=n,accuracy=sum(int(p>=.5)==y for p,y in clipped)/n,
                brier=math.fsum((p-y)**2 for p,y in clipped)/n,
                log_loss=-math.fsum(math.log(p if y else 1-p) for p,y in clipped)/n)


def table(path):
    with gzip.open(path,'rt') as f:
        return list(csv.DictReader(f))


def verify(root,frozen,repeat,evaluation,test_repeat,paper=None):
    files={}
    for rel in ('models.joblib','lock.json','rolling.csv.gz','trials.json','live_rolling.json'):
        sha=digest((frozen/rel).read_bytes())
        if sha!=digest((repeat/rel).read_bytes()):
            raise ValueError('Development replay differs: '+rel)
        files[rel]=sha
    for rel in ('pregame.csv.gz','in_game.csv.gz','scores.json'):
        sha=digest((evaluation/rel).read_bytes())
        if sha!=digest((test_repeat/rel).read_bytes()):
            raise ValueError('Holdout replay differs: '+rel)
        files[rel]=sha
    pre=table(evaluation/'pregame.csv.gz')
    live=table(evaluation/'in_game.csv.gz')
    scores=json.loads((evaluation/'scores.json').read_bytes())
    if len({r['game_id'] for r in pre})!=len(pre):
        raise ValueError('Duplicate holdout game')
    for name,m in scores['pregame'].items():
        for k,v in independent(pre,name).items():
            close(v,m[k],1e-7 if name=='xgboost' else 1e-12)
    for q,m in scores['live'].items():
        for k,v in independent([r for r in live if r['quarter']==q],'prob').items():
            close(v,m[k])
    groups=defaultdict(list)
    for r in table(frozen/'rolling.csv.gz'):
        groups[r['model']].append(r)
    trials=json.loads((frozen/'trials.json').read_bytes())
    for name,rows in groups.items():
        close(independent(rows,'prob')['log_loss'],trials[name]['rolling_log_loss'],
              1e-7 if trials[name]['config']['family']=='xgboost' else 1e-12)
        for fold in trials[name]['folds']:
            if fold['train']['last']>=fold['validate']['first']:
                raise ValueError('Validation overlaps training')
    lock=json.loads((frozen/'lock.json').read_bytes())
    if not lock['training']['last']<lock['calibration']['first']<=lock['calibration']['last']<min(r['date'] for r in pre):
        raise ValueError('Overlapping calibration or holdout')
    output=dict(double_tolerance=1e-12,xgboost_float32_aggregation_tolerance=1e-7,exact_replay=files,rolling_configurations=len(groups),holdout=len(pre),
                live_game_checkpoints=len(live),cache_dir=root.name,orders_submitted=0)
    if paper:
        market=json.loads((paper/'results.json').read_bytes())
        model_file=paper/'by_model.json'
        models=list(json.loads(model_file.read_bytes()).values()) if model_file.exists() else []
        for trial in [*market['trials'],*models]:
            ledger=json.loads((paper/trial['ledger']).read_bytes())
            fills={r['game_id']:r for r in ledger if r['kind']=='local_fill'}
            settlements={r['game_id']:r for r in ledger if r['kind']=='local_settlement'}
            if len(fills)!=trial['orders'] or len(fills)-len(settlements)!=trial['unsettled']:
                raise ValueError('Ledger count mismatch')
            profit=0
            for gid,r in fills.items():
                close(r['cost'],sum(f['shares']*f['price_after_slip']+f['fee'] for f in r['fills']))
                profit-=r['cost']
                if gid in settlements:
                    profit+=settlements[gid]['payout']*r['shares']
            if trial['profit'] is not None:
                close(trial['profit'],profit)
        output['market_scenarios_checked']=len(market['trials'])
        output['market_model_ledgers_checked']=len(models)
    return output


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('data','frozen','repeat','evaluation','test-repeat','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--paper',type=Path)
    a=p.parse_args()
    record(a.out,verify(a.data,a.frozen,a.repeat,a.evaluation,a.test_repeat,a.paper))
