"""Chronological model-family comparison for the NBA learning project."""
import argparse
import gzip
import json
from pathlib import Path
from collections import defaultdict, Counter

import numpy as np
from scipy.special import ndtr, expit, softmax
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler, SplineTransformer, OneHotEncoder
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from threadpoolctl import threadpool_limits

from nba_advanced_period_models import vectors, same_game_weights, SEED
from nba_event_models import score
from nba_three_layer import build
from study_sources import digest, record, save

GRID={'probit':(.1,1.),'bayesian_logistic':(.1,1.),'gam':(3,5),'catboost':(3,6),
      'svm':(.5,2.),'mlp':(16,32),'lstm':(8,16),'tcn':(8,16),'transformer':(8,16),
      'markov':(3,6),'kalman':(.1,1.),'monte_carlo':(5.,50.),'hierarchical':(.1,1.)}


def compact(data):
    x,e,*_=data
    return np.column_stack((x,e[:,:,2:].sum(axis=1)))


def probabilities(p):
    p=np.clip(p,1e-8,None)
    return p/p.sum(axis=1,keepdims=True)


def neural(method, width, train, test):
    import torch
    from torch import nn
    torch.set_num_threads(1); torch.manual_seed(SEED)
    x,e,y,ids,*_=train; tx,te,*_=test
    scaler=StandardScaler().fit(x)
    x=torch.tensor(scaler.transform(x),dtype=torch.float32); tx=torch.tensor(scaler.transform(tx),dtype=torch.float32)
    e=torch.tensor(e,dtype=torch.float32); te=torch.tensor(te,dtype=torch.float32)
    y=torch.tensor(y,dtype=torch.long); w=torch.tensor(same_game_weights(ids),dtype=torch.float32)
    classes=int(y.max())+1
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            if method=='lstm': self.encoder=nn.LSTM(e.shape[2],width,batch_first=True)
            elif method=='tcn': self.encoder=nn.Sequential(nn.Conv1d(e.shape[2],width,3,padding=2),nn.ReLU(),nn.Conv1d(width,width,3,padding=2),nn.ReLU())
            else:
                self.project=nn.Linear(e.shape[2],width); self.position=nn.Parameter(torch.zeros(1,e.shape[1],width)); self.encoder=nn.TransformerEncoder(nn.TransformerEncoderLayer(width,2,width*2,batch_first=True,dropout=.1),1)
            self.head=nn.Linear(width+x.shape[1],classes)
        def forward(self,x,e):
            if method=='lstm': h=self.encoder(e)[0][:,-1]
            elif method=='tcn': h=self.encoder(e.transpose(1,2))[:,:,e.shape[1]-1]
            else: h=self.encoder(self.project(e)+self.position)[:,-1]
            return self.head(torch.cat((x,h),1))
    model=Net(); opt=torch.optim.AdamW(model.parameters(),lr=.004)
    for _ in range(12):
        model.train()
        for ix in torch.randperm(len(x)).split(256):
            opt.zero_grad(); loss=(nn.functional.cross_entropy(model(x[ix],e[ix]),y[ix],reduction='none')*w[ix]).mean(); loss.backward(); opt.step()
    model.eval()
    with torch.no_grad(): return torch.cat([model(tx[i:i+512],te[i:i+512]).softmax(1) for i in range(0,len(tx),512)]).numpy()


def markov(train,test,width,target):
    x,_,y,ids,lead,_=train; tx,_,_,_,tl,_=test
    def state(row,margin):
        return (int(row[1]),int(np.clip(np.floor(margin/width),-10,10)),int(np.digitize(row[0],[-.5,.5])))
    counts=defaultdict(lambda:np.ones(int(max(y))+1))
    global_counts=np.bincount(y)+1
    transitions=defaultdict(Counter)
    for i,row in enumerate(x):
        current=state(row,lead[i]); counts[current][y[i]]+=1
        if i+1<len(x) and ids[i]==ids[i+1]:
            transitions[current][state(x[i+1],lead[i+1])]+=1
    cache={}
    def value(current):
        if current not in cache:
            local=counts.get(current,global_counts); local=local/local.sum()
            successors=transitions.get(current)
            if target=='game' and successors:
                future=sum((n*value(s) for s,n in successors.items()),np.zeros(len(local)))
                local=(future+2*local)/(sum(successors.values())+2)
            cache[current]=local
        return cache[current]
    return probabilities(np.array([value(state(row,margin)) for row,margin in zip(tx,tl)]))


def kalman(data,q):
    x,e,*_=data
    # Last-event scoring differential, latent rate filtered in event order.
    from nba_event_replay import COUNTS
    keys=list(COUNTS); point=keys.index('points'); n=len(keys)
    mean=np.zeros(len(x)); var=np.ones(len(x))
    for i in range(e.shape[1]):
        active=e[:,i,0]>0; obs=e[:,i,2+point]-e[:,i,2+n+point]; pred=var+q; gain=pred/(pred+2.)
        mean=np.where(active,mean+gain*(obs-mean),mean); var=np.where(active,(1-gain)*pred,var)
    return np.column_stack((compact(data),mean,var))


def model(method,setting,train,test,target,teams):
    x,_,y,ids,_,margin=train; tx,_,_,tids,lead,_=test
    w=same_game_weights(ids); classes=int(max(y))+1
    if method in ('lstm','tcn','transformer'): return neural(method,setting,train,test)
    if method=='markov': return markov(train,test,setting,target)
    a,b=compact(train),compact(test)
    if method=='monte_carlo':
        m=make_pipeline(StandardScaler(),Ridge(alpha=setting)); m.fit(a,margin,ridge__sample_weight=w)
        residual=margin-m.predict(a); rng=np.random.default_rng(SEED)
        simulations=lead[:,None]+m.predict(b)[:,None]+rng.choice(residual,(len(b),512),p=w/w.sum())
        if target=='game': p=(simulations>0).mean(1); return probabilities(np.c_[1-p,p])
        return probabilities(np.c_[(simulations<-.5).mean(1),(abs(simulations)<=.5).mean(1),(simulations>.5).mean(1)])
    if method=='kalman': a,b=kalman(train,setting),kalman(test,setting)
    if method=='hierarchical':
        enc=OneHotEncoder(handle_unknown='ignore',sparse_output=False); ta=enc.fit_transform([teams[g] for g in ids]); tb=enc.transform([teams[g] for g in tids]); sc=StandardScaler().fit(a); a=np.c_[sc.transform(a),ta*.25]; b=np.c_[sc.transform(b),tb*.25]
    if method in ('probit','bayesian_logistic','hierarchical'):
        if method!='hierarchical':
            sc=StandardScaler().fit(a); a,b=sc.transform(a),sc.transform(b)
        a=np.c_[np.ones(len(a)),a]; b=np.c_[np.ones(len(b)),b]; out=[]
        for c in range(classes):
            label=(y==c).astype(float)
            def loss(beta):
                z=a@beta; p=np.clip(ndtr(z) if method=='probit' else expit(z),1e-9,1-1e-9)
                slope=np.exp(-z*z/2)/np.sqrt(2*np.pi) if method=='probit' else p*(1-p)
                return -np.sum(w*(label*np.log(p)+(1-label)*np.log1p(-p)))+setting*np.dot(beta,beta)/2, a.T@(w*(p-label)*slope/(p*(1-p)))+setting*beta
            fit=minimize(loss,np.zeros(a.shape[1]),jac=True,method='L-BFGS-B'); z=b@fit.x
            if method=='probit': out.append(ndtr(z))
            else:
                p=expit(a@fit.x); h=a.T@((w*p*(1-p))[:,None]*a)+setting*np.eye(a.shape[1]); var=np.sum((b@np.linalg.pinv(h))*b,axis=1); out.append(expit(z/np.sqrt(1+np.pi*var/8)))
        return probabilities(np.column_stack(out))
    if method=='catboost':
        from catboost import CatBoostClassifier
        m=CatBoostClassifier(iterations=100,depth=setting,learning_rate=.08,verbose=False,thread_count=2,random_seed=SEED,allow_writing_files=False);m.fit(a,y,sample_weight=w);return m.predict_proba(b)
    if method=='gam': m=make_pipeline(StandardScaler(),SplineTransformer(n_knots=setting,degree=2),LogisticRegression(C=.1,max_iter=500)); m.fit(a,y,logisticregression__sample_weight=w)
    elif method=='svm': m=make_pipeline(StandardScaler(),SVC(C=setting,probability=True,random_state=SEED));m.fit(a,y,svc__sample_weight=w)
    elif method=='mlp': m=make_pipeline(StandardScaler(),MLPClassifier(hidden_layer_sizes=(setting,),max_iter=100,random_state=SEED));m.fit(a,y)
    else: m=make_pipeline(StandardScaler(),LogisticRegression(C=setting if method=='hierarchical' else .1,max_iter=500));m.fit(a,y,logisticregression__sample_weight=w)
    return m.predict_proba(b)


def main(args):
    corpus,coverage,hashes=build(args.schedule,args.context,args.players,args.pregame,expanded=True,comparison=True)
    games=json.loads(args.schedule.read_bytes())['games']; teams={g['game_id']:(g['home'],g['away']) for g in games}
    result={}; receipts={}
    for target in ('game','next_period'):
        train=vectors(corpus[2023]['boundary']+corpus[2024]['boundary'],target); val=vectors(corpus[2025]['boundary'],target); final=vectors(corpus[2023]['boundary']+corpus[2024]['boundary']+corpus[2025]['boundary'],target); test=vectors(corpus[2026]['boundary'],target)
        selected={}; vp={}; tp={}; errors={}
        for name,settings in GRID.items():
            if args.methods and name not in args.methods: continue
            try:
                trials=[]
                for setting in settings:
                    p=model(name,setting,train,val,target,teams); trials.append((score(val[2],p,val[3]),setting,p))
                best=min(trials,key=lambda t:t[0]['log_loss']); selected[name]={'setting':best[1],'trials':[{'setting':t[1],**t[0]} for t in trials]}; prediction=model(name,best[1],final,test,target,teams);vp[name]=best[2];tp[name]=prediction;print(target,name,score(test[2],tp[name],test[3]),flush=True)
            except Exception as exc: errors[name]=f'{type(exc).__name__}: {exc}';print(target,name,errors[name],flush=True)
        names=list(vp); va=np.stack([vp[n] for n in names],axis=1); te=np.stack([tp[n] for n in names],axis=1)
        stack=LogisticRegression(C=.1,max_iter=500);stack.fit(va.reshape(len(va),-1),val[2],sample_weight=same_game_weights(val[3]));tp['stacking']=stack.predict_proba(te.reshape(len(te),-1))
        # Gating weights depend on quarter and pregame strength, optimized only on 2025 predictions.
        z=np.c_[np.ones(len(va)),val[0][:,:2]]; tz=np.c_[np.ones(len(te)),test[0][:,:2]]; yy=val[2]; weights=same_game_weights(val[3]); actual=va[np.arange(len(va)),:,yy]
        def objective(beta):
            gate=softmax(z@beta.reshape(z.shape[1],-1),axis=1); p=np.clip((gate*actual).sum(1),1e-8,1); return -np.sum(weights*np.log(p))+.5*np.dot(beta,beta)
        fit=minimize(objective,np.zeros(z.shape[1]*len(names)),method='L-BFGS-B');tp['mixture_of_experts']=(softmax(tz@fit.x.reshape(z.shape[1],-1),axis=1)[:,:,None]*te).sum(1)
        result[target]={'selection':selected,'errors':errors,'metrics':{k:score(test[2],p,test[3]) for k,p in tp.items()},'experts':names}
        receipts[target]=[{'game_id':g,'label':int(test[2][i]),'ordinal':i,**{k:p[i].tolist() for k,p in tp.items()}} for i,g in enumerate(test[3])]
        record(args.out/f'{target}.json',result[target])
    record(args.out/'results.json',dict(code_sha256=digest(Path(__file__).read_bytes()),scope='2025 selection; 2026 previously explored sports evaluation, no market returns',coverage=coverage,hashes=hashes,results=result,orders_submitted=0));save(args.out/'predictions.json.gz',gzip.compress(json.dumps(receipts,separators=(',',':')).encode(),mtime=0))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('schedule','context','players','pregame','out'):p.add_argument(k,type=Path)
    p.add_argument('--methods',nargs='+',choices=tuple(GRID))
    args=p.parse_args();args.out.mkdir(parents=True,exist_ok=False)
    with threadpool_limits(limits=2):main(args)
