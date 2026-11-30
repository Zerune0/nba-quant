"""Independently recompute chronological selections and per-game metrics; compare a full rerun."""
import argparse
import csv
import gzip
import json
import math
from collections import Counter
from pathlib import Path

from study_sources import digest, record


def scores(rows, key):
    hits=0
    brier=loss=0.
    bins=Counter()
    errors=Counter()
    for r in rows:
        y=int(r['result'])
        p=float(r[key])
        if not 0<=p<=1 or y not in (0,1):
            raise ValueError('Invalid prediction')
        hits+=int((p>=.5)==y)
        brier+=(p-y)**2
        p=min(1-1e-12,max(1e-12,p))
        loss-=math.log(p if y else 1-p)
        errors[int(10*p)]+=p-y
        bins[int(10*p)]+=1
    n=len(rows)
    return dict(n=n,hits=hits,accuracy=hits/n,brier=brier/n,log_loss=loss/n,ece=sum(map(abs,errors.values()))/n)


def check(actual, expected):
    if set(actual)!=set(expected) or any(abs(actual[k]-expected[k])>1e-11 for k in actual):
        raise ValueError(f'Metric mismatch: {actual} / {expected}')


def verify(first, second, protocol):
    spec=json.loads(protocol.read_bytes())
    results=json.loads((first/'results.json').read_bytes())
    if results['protocol_sha256']!=digest(protocol.read_bytes()):
        raise ValueError('Protocol differs')
    file_set={p.name for p in first.iterdir()}
    if file_set!={p.name for p in second.iterdir()}:
        raise ValueError('Run file sets differ')
    hashes={}
    for name in sorted(file_set):
        hashes[name]=digest((first/name).read_bytes())
        if hashes[name]!=digest((second/name).read_bytes()):
            raise ValueError('Nonreproducible file: '+name)
    keys=['elo']+[w+'_'+k for w in spec['window_years'] for k in spec['models']]
    folds={}
    seen=set()
    outer=[]
    for y in range(spec['first_inner_season'],spec['last_outer_season']+2):
        if y>=spec['first_outer_season']:
            past=[r for season in range(y-spec['selection_years'],y) for r in folds[season]]
            ranking={k:scores(past,k) for k in keys}
            winner=min(keys,key=lambda k:(-ranking[k]['hits'],ranking[k]['log_loss'],k))
            dec=json.loads((first/f'decision-{y}.json').read_bytes())
            if dec['selected']!=winner or dec['validation']['last']!=max(r['date'] for r in past):
                raise ValueError('Winner or selection date mismatch')
            for k in keys:
                check(ranking[k],dec['ranking'][k])
        if y>spec['last_outer_season']:
            if results['future_candidate']!=winner:
                raise ValueError('Forward choice mismatch')
            break
        with gzip.open(first/f'predictions-{y}.csv.gz','rt') as handle:
            rows=list(csv.DictReader(handle))
        for r in rows:
            if r['game_id'] in seen or int(r['season'])!=y:
                raise ValueError('Duplicate game or wrong season')
            seen.add(r['game_id'])
        first_day=min(r['date'] for r in rows)
        meta=next(f for f in results['folds'] if f['season']==y)
        if any(v['last']>=first_day for v in meta['training'].values()):
            raise ValueError('Training overlap')
        if y>=spec['first_outer_season']:
            if dec['validation']['last']>=first_day:
                raise ValueError('Validation overlap')
            for r in rows:
                p=min(1-1e-8,max(1e-8,float(r[winner])))
                pc=1/(1+math.exp(-dec['platt_intercept']-dec['platt_slope']*math.log(p/(1-p))))
                if r['chosen']!=winner or r['selected_raw']!=r[winner] or abs(pc-float(r['selected_platt']))>1e-12:
                    raise ValueError('Selected or calibrated probability mismatch')
            outer.extend(rows)
        folds[y]=rows
    for k,s in results['scores'].items():
        check(scores(outer,k),s)
    return dict(protocol_sha256=results['protocol_sha256'],sha256=hashes,unique_inner_and_outer_games=len(seen),
                scored_outer_games=len(outer),candidates=len(keys),independent_metric_tolerance=1e-11,
                dates_and_selections_verified=True,replay_identical=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ('first','second','protocol','receipt'):
        parser.add_argument(k,type=Path)
    a=parser.parse_args()
    record(a.receipt,verify(a.first,a.second,a.protocol))
