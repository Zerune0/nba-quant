"""Reconcile new model predictions with the previously published same-cohort baselines."""
import argparse
import gzip
import json
from pathlib import Path
import numpy as np
from nba_event_models import score
from nba_event_comparison import paired_interval
from study_sources import digest, record


def verify(new, original, result):
    result_data=json.loads(result.read_bytes())
    with gzip.open(new,'rt') as f: a=json.load(f)
    with gzip.open(original,'rt') as f: b=json.load(f)
    output={}
    for target,rows in a.items():
        fields=('game_id','label','ordinal')
        assert [tuple(r[k] for k in fields) for r in rows]==[tuple(r[k] for k in fields) for r in b[target]], 'Changed cohort'
        y=np.array([r['label'] for r in rows]); ids=np.array([r['game_id'] for r in rows]); baseline=np.array([r['logistic'] for r in b[target]])
        metrics={}; paired={}
        for name in rows[0]:
            if name in fields: continue
            p=np.array([r[name] for r in rows]); assert np.isfinite(p).all() and (p>=0).all() and np.allclose(p.sum(1),1), name
            metrics[name]=score(y,p,ids)
            for key,value in metrics[name].items(): np.testing.assert_allclose(value,result_data['results'][target]['metrics'][name][key])
            paired[name]=paired_interval(y,ids,p,baseline)
        output[target]=dict(metrics=metrics,paired_vs_logistic=paired,existing={k:score(y,np.array([r[k] for r in b[target]]),ids) for k in b[target][0] if k not in fields})
    return dict(results=output,new_sha256=digest(new.read_bytes()),baseline_sha256=digest(original.read_bytes()),orders_submitted=0)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('new','original','result','out'):p.add_argument(k,type=Path)
    a=p.parse_args();record(a.out,verify(a.new,a.original,a.result))
