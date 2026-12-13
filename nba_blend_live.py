"""Freeze and evaluate the fixed next-quarter 90/10 margin and GRU blend."""
import argparse
import gzip
import io
import json
import shutil
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
from scipy.special import logit
from threadpoolctl import threadpool_limits

from nba_advanced_period_models import event_vector, gru_probabilities
from nba_gam_margin_study import FEATURES, distribution_probability, mean_model, residuals, weights
from nba_paired_ensembles import collect, tensors
from nba_three_layer_depth import build
from study_sources import digest, record

METHODS=('constant_margin','gru','margin_gru_90_10')


def freeze(schedule,context,players,pregame,depth,study,out):
    corpus,ticks,observer=collect()
    _,_,sources=build(schedule,context,players,pregame,observer=observer)
    study_results=json.loads((study/'results.json').read_bytes())
    if (digest(schedule.read_bytes())!=study_results['schedule_sha256']
            or json.loads(json.dumps(sources))!=study_results['inputs']):
        raise ValueError('Historical inputs differ from the published ensemble')
    selection=json.loads((study/'next_period-validation.json').read_bytes())
    margin_alpha,_=selection['single']['constant_margin']['setting']
    gru_hidden=selection['single']['gru']['setting']
    weight=selection['pairs']['constant_margin+gru']['weight']
    if weight!=.9:
        raise ValueError('Historical blend does not match the approved weight')
    lock=json.loads((depth/'lock.json').read_bytes())
    out.mkdir()
    for name,sha in lock['files'].items():
        path=depth/name
        if digest(path.read_bytes())!=sha:
            raise ValueError('Parent artifact hash mismatch')
        (out/name).parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(path,out/name)
    export=out/'blend'
    export.mkdir()
    folds=[corpus[y,'next_period'] for y in (2023,2024,2025)]
    test=corpus[2026,'next_period']
    mapping={r[0]:year for year,rows in zip((2023,2024,2025,2026),[*folds,test],strict=True) for r in rows}
    fit,test_design=(tensors(rows,ticks,mapping,'next_period') for rows in (sum(folds,[]),test))
    mean=mean_model(sum(folds,[]),margin_alpha)
    calibration,error=residuals(folds,margin_alpha)
    sigma=float(np.sqrt(np.average(np.maximum(error**2,1.),weights=weights(calibration))))
    joblib.dump(mean,export/'margin.joblib')
    gru=gru_probabilities(fit,test_design,gru_hidden,export)
    constant=distribution_probability(mean.predict(test_design[0]),sigma)
    saved=json.loads(gzip.decompress((study/'predictions.json.gz').read_bytes()))['next_period']
    if [(r[0],r[1]) for r in test]!=[(r['game_id'],r['period']) for r in saved]:
        raise ValueError('Published evaluation checkpoint identity changed')
    parity={}
    for name,values in [('constant_margin',constant),('gru',gru)]:
        archived=np.asarray([r[name] for r in saved])
        np.testing.assert_allclose(values,archived,rtol=0,atol=1e-7)
        parity[name]=float(np.max(np.abs(values-archived)))
    files={str(p.relative_to(out)):digest(p.read_bytes()) for p in out.rglob('*') if p.is_file()}
    record(out/'lock.json',{**lock,'frozen_at':datetime.now(timezone.utc).isoformat(),'files':files,
        'blend':dict(weight=weight,margin_alpha=margin_alpha,gru_hidden=gru_hidden,sigma=sigma,parity=parity,
            study_validation_sha256=digest((study/'next_period-validation.json').read_bytes()),
            parent_sha256=digest((depth/'lock.json').read_bytes()))})


@lru_cache(maxsize=2)
def load(root, sha):
    import torch

    raw=(root/'lock.json').read_bytes()
    if digest(raw)!=sha:
        raise ValueError('Blend model lock changed')
    lock=json.loads(raw)
    data={}
    for name in ('margin.joblib','gru-scaler.joblib','gru.pt'):
        key='blend/'+name
        content=(root/key).read_bytes()
        if digest(content)!=lock['files'][key]:
            raise ValueError('Blend model bytes changed')
        data[name]=content
    torch.set_num_threads(1)
    return (joblib.load(io.BytesIO(data['margin.joblib'])),
            joblib.load(io.BytesIO(data['gru-scaler.joblib'])),
            torch.jit.load(io.BytesIO(data['gru.pt']),map_location='cpu').eval(),lock['blend'])


def predict(root,sha,blocks,events):
    import torch

    mean,scaler,gru,config=load(root,sha)
    static=np.asarray([sum((blocks[key] for key in FEATURES),[])])
    margin=distribution_probability(mean.predict(static),config['sigma'])[0]
    with torch.inference_mode():
        x=torch.tensor(scaler.transform(static),dtype=torch.float32)
        seq=torch.as_tensor(event_vector(events)[None,:,:])
        sequence=gru(x,seq).softmax(1)[0].numpy().astype(float)
    weight=config['weight']
    if weight!=.9:
        raise ValueError('Live ensemble weight changed')
    return dict(zip(METHODS,(margin.tolist(),sequence.tolist(),(weight*margin+(1-weight)*sequence).tolist()),strict=True))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('schedule','context','players','pregame','depth','study','out'):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    with threadpool_limits(limits=2):
        freeze(args.schedule,args.context,args.players,args.pregame,args.depth,args.study,args.out)
