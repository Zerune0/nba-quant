"""Same-cohort comparison of tabular, sequential and margin models."""
import argparse
import gzip
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
from lightgbm import LGBMClassifier
from scipy.special import ndtr
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

from nba_event_comparison import paired_interval
from nba_event_models import score
from nba_event_replay import COUNTS
from nba_three_layer import build
from study_sources import digest, record, save

ROOT=Path(__file__).resolve().parent
SPEC=ROOT/'experiments/advanced-period-models/protocol.json'
SEED=2711
GRID={'logistic':(.1,1.,10.),'forest':(4,8),'lightgbm':(3,6),'xgboost':(3,6),
      'gru':(8,16),'remaining_margin':(5.,50.,250.)}
LIVE_METHODS={'game':('logistic','lightgbm','forest'),'next_period':('logistic','gru')}


def event_vector(events):
    ticks=np.zeros((20,2+2*len(COUNTS)),dtype=np.float32)
    for i,e in enumerate(events[-20:],start=20-len(events[-20:])):
        ticks[i]=[1,e['clock']/720,*[e[side].get(k,0) for side in ('home','away') for k in COUNTS]]
    return ticks


def vectors(rows,target):
    decay='0.25' if target=='game' else '0.5'  # Locked in the preceding historical feature study.
    static,sequence,y,ids,lead,margin=[],[],[],[],[],[]
    for gid,team,period,players,full,next_,current,remaining,quarter,events in rows:
        static.append(team+period+players[decay])
        sequence.append(event_vector(events))
        y.append(full if target=='game' else next_)
        ids.append(gid)
        lead.append(current if target=='game' else 0)
        margin.append(remaining if target=='game' else quarter)
    return tuple(map(np.asarray,(static,sequence,y,ids,lead,margin)))


def same_game_weights(ids):
    _,index,counts=np.unique(ids,return_inverse=True,return_counts=True)
    return (len(ids)/len(counts))/counts[index]


def tabular(static,ticks):
    return np.column_stack((static,ticks.reshape(len(static),-1)))


def gru_probabilities(train,test,hidden,export=None):
    import torch
    from torch import nn
    # Avoid a CPU OpenMP barrier hang when PyTorch and the tree libraries coexist.
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    x,events,y,ids,*_=train
    tx,te,*_=test
    scaler=StandardScaler().fit(x)
    x=torch.tensor(scaler.transform(x),dtype=torch.float32)
    tx=torch.tensor(scaler.transform(tx),dtype=torch.float32)
    events=torch.as_tensor(events)
    te=torch.as_tensor(te)
    labels=torch.tensor(y,dtype=torch.long)
    weights=torch.tensor(same_game_weights(ids),dtype=torch.float32)
    classes=int(max(y))+1

    class Network(nn.Module):
        def __init__(self):
            super().__init__()
            self.gru=nn.GRU(events.shape[2],hidden,batch_first=True)
            self.output=nn.Linear(hidden+x.shape[1],classes)

        def forward(self, static, sequence):
            _,h=self.gru(sequence)
            return self.output(torch.cat((static,h[0]),dim=1))

    model=Network()
    optimizer=torch.optim.AdamW(model.parameters(),lr=.006,weight_decay=.01)
    criterion=nn.CrossEntropyLoss(reduction='none')
    model.train()
    for _ in range(20):
        for ix in torch.randperm(len(x)).split(256):
            optimizer.zero_grad()
            loss=(criterion(model(x[ix],events[ix]),labels[ix])*weights[ix]).mean()
            loss.backward()
            optimizer.step()
    model.eval()
    with torch.no_grad():
        if export:
            joblib.dump(scaler,export/'gru-scaler.joblib')
            torch.jit.trace(model,(tx[:1],te[:1])).save(str(export/'gru.pt'))
        return torch.cat([model(tx[i:i+512],te[i:i+512]).softmax(dim=1)
                          for i in range(0,len(tx),512)]).numpy().astype(float)


def predictions(method,setting,train,test,target,export=None):
    if method=='gru':
        return gru_probabilities(train,test,setting,export)
    x,events,y,ids,_,margin=train
    tx,te,_,_,lead,_=test
    x,tx=tabular(x,events),tabular(tx,te)
    weights=same_game_weights(ids)
    if method=='remaining_margin':
        ridge=make_pipeline(StandardScaler(),Ridge(alpha=setting))
        ridge.fit(x,margin,ridge__sample_weight=weights)
        sigma=max(1.,float(np.sqrt(np.average((margin-ridge.predict(x))**2,weights=weights))))
        mean=lead+ridge.predict(tx)
        if target=='game':
            p=ndtr(mean/sigma)
            return np.column_stack((1-p,p))
        loss=ndtr((-.5-mean)/sigma)
        win=ndtr((mean-.5)/sigma)
        return np.column_stack((loss,1-loss-win,win)).clip(0,1)
    if method=='logistic':
        m=make_pipeline(StandardScaler(),LogisticRegression(C=setting,max_iter=500))
        m.fit(x,y,logisticregression__sample_weight=weights)
        if export:
            joblib.dump(m,export/'logistic.joblib')
        return m.predict_proba(tx)
    common=dict(n_estimators=100,max_depth=setting,n_jobs=2,random_state=SEED)
    m={'forest':lambda:RandomForestClassifier(**common,min_samples_leaf=24,max_features=.65),
       'lightgbm':lambda:LGBMClassifier(**common,num_leaves=min(32,2**setting),learning_rate=.05,
                        verbosity=-1,deterministic=True,force_col_wise=True),
       'xgboost':lambda:XGBClassifier(**common,learning_rate=.06,tree_method='hist')}[method]()
    m.fit(x,y,sample_weight=weights)
    if method=='lightgbm':
        if export:
            m.booster_.save_model(str(export/'lightgbm.txt'))
        p=m.booster_.predict(tx,num_threads=2)
        return np.column_stack((1-p,p)) if p.ndim==1 else p
    if export:
        joblib.dump(m,export/f'{method}.joblib')
    return m.predict_proba(tx)


def freeze_live(args):
    published=SPEC.parent
    original=json.loads((published/'results.json').read_bytes())
    corpus,_,hashes=build(args.schedule,args.context,args.players,args.pregame,expanded=True,comparison=True)
    if (json.loads(json.dumps(hashes))!=original['inputs']
            or digest(args.schedule.read_bytes())!=original['schedule_sha256']):
        raise ValueError('Historical inputs differ from the published comparison')
    archived=json.loads(gzip.decompress((published/'predictions.json.gz').read_bytes()))
    selections={}
    parity={}
    for target,methods in LIVE_METHODS.items():
        (args.out/target).mkdir()
        selection=json.loads((published/f'{target}-selection.json').read_bytes())
        train=vectors(sum((corpus[year]['boundary'] for year in (2023,2024,2025)),[]),target)
        test=vectors(corpus[2026]['boundary'],target)
        if test[3].tolist()!=[row['game_id'] for row in archived[target]]:
            raise ValueError('Archived scoring cohort changed')
        selections[target]={m:selection[m]['setting'] for m in methods}
        parity[target]={}
        for method,setting in selections[target].items():
            p=predictions(method,setting,train,test,target,args.out/target)
            expected=np.asarray([row[method] for row in archived[target]])
            np.testing.assert_allclose(p,expected,rtol=0,atol=1e-7)
            parity[target][method]=float(np.max(np.abs(p-expected)))
    files={str(p.relative_to(args.out)):digest(p.read_bytes()) for p in sorted(args.out.glob('*/*'))}
    record(args.out/'lock.json',dict(frozen_at=datetime.now(timezone.utc).isoformat(),
        training_end_season=2025,selection_season=2025,selections=selections,files=files,
        published_results_sha256=digest((published/'results.json').read_bytes()),parity=parity))


def run(args):
    import torch
    corpus,coverage,hashes=build(args.schedule,args.context,args.players,args.pregame,expanded=True,comparison=True)
    print('Archive verified:', {year: info['boundary'] for year, info in coverage.items()}, flush=True)
    final={}
    audit={}
    for target in ('game','next_period'):
        early=corpus[2023]['boundary']+corpus[2024]['boundary']
        validation=corpus[2025]['boundary']
        fit_data=vectors(early,target)
        val_data=vectors(validation,target)
        selections={}
        for method,settings in GRID.items():
            print(f'{target}: selecting {method}', flush=True)
            trials=[]
            for setting in settings:
                p=predictions(method,setting,fit_data,val_data,target)
                trials.append(dict(setting=setting,**score(val_data[2],p,val_data[3])))
            chosen=min(trials,key=lambda r:r['log_loss'])
            selections[method]=dict(setting=chosen['setting'],validation=trials)
        record(args.out/f'{target}-selection.json',selections)
        all_train=vectors(early+validation,target)
        test=vectors(corpus[2026]['boundary'],target)
        probs={}
        for m in GRID:
            print(f'{target}: evaluating {m}', flush=True)
            probs[m]=predictions(m,selections[m]['setting'],all_train,test,target)
            if not np.isfinite(probs[m]).all() or not np.allclose(probs[m].sum(1),1.):
                raise ValueError('Invalid distribution: '+m)
        y,ids=test[2:4]
        final[target]=dict(metrics={k:score(y,p,ids) for k,p in probs.items()},paired={
            k:paired_interval(y,ids,p,probs['logistic']) for k,p in probs.items() if k!='logistic'})
        # Store per-state probabilities and labels so scores can be audited without refitting.
        audit[target]=[dict(game_id=g,label=int(y[i]),ordinal=i,**{k:p[i].tolist() for k,p in probs.items()})
                       for i,g in enumerate(ids)]
        print(target,{k:v['setting'] for k,v in selections.items()},flush=True)
    save(args.out/'predictions.json.gz',gzip.compress(json.dumps(audit,separators=(',',':')).encode(),mtime=0))
    record(args.out/'results.json',dict(coverage=coverage,inputs=hashes,metrics=final,seed=SEED,
            torch_version=str(torch.__version__),schedule_sha256=digest(args.schedule.read_bytes()),
            protocol_sha256=digest(SPEC.read_bytes()),code_sha256=digest(Path(__file__).read_bytes()),
            builder_sha256=digest((ROOT/'nba_three_layer.py').read_bytes())))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ('schedule','context','players','pregame','out'):
        parser.add_argument(k,type=Path)
    parser.add_argument('--freeze-live',action='store_true')
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    try:
        with threadpool_limits(limits=2):
            (freeze_live if args.freeze_live else run)(args)
    except Exception as exc:
        record(args.out/'failure.json',dict(kind=type(exc).__name__,error=str(exc)))
        raise
