"""Fixed ensemble and market uncertainty/risk sensitivity on retired development cohorts."""
import argparse
import gzip
import json
from itertools import product
from pathlib import Path
from decimal import Decimal as D

import numpy as np
from nba_event_models import score
from nba_early_market_features import read, evaluate
from nba_executable_entry_candidate import candidate
from nba_period_compare import prepare
from nba_score_time_execution_study import event_inputs
from study_sources import digest, record


def sports(path):
    source=json.load(gzip.open(path,'rt'))
    output={}
    for task,rows in source.items():
        y=np.array([r['label'] for r in rows]); ids=np.array([r['game_id'] for r in rows])
        names=('logistic','forest','lightgbm','xgboost','gru','remaining_margin')
        p={n:np.array([r[n] for r in rows]) for n in names}
        p['equal_three']=(p['logistic']+p['forest']+p['lightgbm'])/3
        p['equal_six']=sum(p[n] for n in names)/6
        p['forest_lightgbm']=(p['forest']+p['lightgbm'])/2
        p['margin_gru_90_10']=.9*p['remaining_margin']+.1*p['gru']
        output[task]={n:score(y,v,ids) for n,v in p.items()}
    return output


def study(args):
    source=read(args.forecasts); rows=source['predictions']; proto=read(args.protocol)
    a=args.archive; base=source['policy']; inputs=prepare(a,a/'prior.csv.gz',a/'boundaries.json',a/'books/hours',a/'pregame-quotes.json')
    wide={**base,'execution_delay_seconds':10}
    contracts,events,_=event_inputs([{**r,'entry_p_home':r['p_market']} for r in rows],inputs,a/'summaries',proto,wide)
    lookup={f"{r['game_id']}:q{r['period']}":r for r in rows}
    variants={}
    for name,weight in product(('score_time','reference','joint_rotation','joint_remaining'),(.25,.5,.75,1.)):
        variants[f'{name}:{weight}']=[r['p_market']+weight*(r['predictions'][name]-r['p_market']) for r in rows]
    variants['market']=[r['p_market'] for r in rows]
    variants['consensus']=[sum(r['predictions'][n] for n in ('score_time','reference','joint_rotation','joint_remaining'))/4 for r in rows]
    variants['uncertainty']=[r['p_market']+(sum(r['predictions'][n] for n in ('score_time','reference','joint_rotation','joint_remaining'))/4-r['p_market'])/(1+10*np.std([r['predictions'][n] for n in ('score_time','reference','joint_rotation','joint_remaining')])) for r in rows]
    results=[]; metrics={}
    for name,values in variants.items():
        indexed={f"{r['game_id']}:q{r['period']}":float(p) for r,p in zip(rows,values)}
        metrics[name]=evaluate([{**r,'predictions':{'fusion':float(p)}} for r,p in zip(rows,values)],'fusion')
        stream=[{**e,'entry_p_home':indexed[e['id']]} if e['kind']=='checkpoint' else e for e in events]
        for delay,fee,depth,stake in ((3,'0.05','0.10','10'),(3,'0.05','0.10','5'),(5,'0.075','0.05','10'),(10,'0.10','0.025','10')):
            policy={**base,'execution_delay_seconds':delay,'max_snapshot_depth_fraction':depth,'single_entry_cash_cap':stake,'allow_intraday_sell':False}
            fees={gid:{**c,'fee_rate':fee} for gid,c in contracts.items()}
            r=candidate(stream,fees,policy,'all_periods',False)
            r.pop('checkpoint_decisions'); results.append(dict(model=name,delay=delay,fee=fee,depth=depth,stake=stake,**r))
        print(name,metrics[name]['log_loss'],results[-4]['net_profit'],flush=True)
    dynamic=[]
    for name in ('consensus','uncertainty','joint_remaining:0.25'):
        indexed={f'{r["game_id"]}:q{r["period"]}':float(p) for r,p in zip(rows,variants[name])}
        for variable,kelly in product((False,True),(None,'0.10','0.25')):
            stream=[]
            for e in events:
                if e['kind']=='checkpoint':
                    r=lookup[e['id']]
                    dispersion=float(np.std([r['predictions'][n] for n in ('score_time','reference','joint_rotation','joint_remaining')]))
                    edge=.03+min(.03,dispersion)+(.005 if r['period']==1 else 0) if variable else .03
                    e={**e,'entry_p_home':indexed[e['id']],'research_entry_edge':str(edge)}
                stream.append(e)
            policy={**base,'allow_intraday_sell':False,'research_dynamic_risk':True}
            if kelly is not None: policy['research_kelly_fraction']=kelly
            result=candidate(stream,contracts,policy,'all_periods',False)
            result.pop('checkpoint_decisions')
            dynamic.append(dict(model=name,variable_edge=variable,kelly_fraction=kelly,**result))
    record(args.out,dict(dynamic=dynamic,scope='Fixed recipes on previously explored sports and market development samples; no selection on reserved tests',sports=sports(args.sports),market_metrics=metrics,trials=results,forecasts_sha256=digest(args.forecasts.read_bytes()),sports_sha256=digest(args.sports.read_bytes()),orders_submitted=0,production_selection=None))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('archive','forecasts','protocol','sports','out'): p.add_argument(k,type=Path)
    study(p.parse_args())
