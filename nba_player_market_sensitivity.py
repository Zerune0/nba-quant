"""Prior-only player sensitivity and nested calibration on retired market development data."""
import argparse
from collections import Counter,defaultdict
from pathlib import Path

import numpy as np
from scipy.special import expit,logit
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from nba_early_market_features import FIRST,LAST,collect,evaluate,fit,read,sample_weight
from nba_event_feature_rounds import opening_lineups
from nba_event_replay import ordered,replay
from nba_executable_entry_candidate import candidate
from nba_period_compare import prepare
from nba_score_time_execution_study import event_inputs
from nba_three_layer import box_rows,game_rows
from nba_three_layer_depth import adjusted_ratings,update_exposure
from study_sources import digest,record

# (season decay, recent appearance weight, recent window, exposure, ability)
BASE=(.5,.25,10,'remaining','both')
CONFIGS={'score_time':None,'reference':BASE}
for field,values in (
    (0,(.25,.75,1.)),(1,(0.,.5,.75,1.)),(2,(5,20)),
    (3,('rotation','lineup')),(4,('points','plus_minus','rapm'))):
    label=('season','recent_weight','recent_window','exposure','ability')[field]
    for value in values:
        c=list(BASE)
        c[field]=value
        CONFIGS[f'{label}_{value}']=tuple(c)
CALIBRATORS=('raw','platt','isotonic')


def check_file(root,item,name):
    path=root/name
    if digest(path.read_bytes())!=item['sha256']:
        raise ValueError(f'Historical file checksum mismatch: {name}')
    return path


def prior_rapm(context,games):
    selected=sorted((g for g in games if g['season']==2026 and g['date']<FIRST),
                    key=lambda g:(g['date'],g['game_id']))[-120:]
    index={x.get('file'):x for x in read(context/'manifest.json')['files'] if x.get('state')=='verified'}
    ids={g['game_id'] for g in selected}
    pbp=check_file(context,index['play_by_play_2026.parquet'],'play_by_play_2026.parquet')
    roster=check_file(context,index['game_rosters_2026.parquet'],'game_rosters_2026.parquet')
    starts=opening_lineups(roster)
    events=game_rows(pbp,ids)
    stints=[]
    accepted=0
    rejected=[]
    for g in selected:
        gid=g['game_id']
        try:
            states=list(replay(ordered(events[gid]),starts.get(gid),recover_lineups=True,actor_evidence=True))
            if states[-1]['score']!=(g['home_score'],g['away_score']) or states[-1]['seconds_left']:
                raise ValueError('Terminal discrepancy')
            elapsed=Counter()
            part=defaultdict(lambda:np.zeros(2))
            previous=None
            for s in states:
                update_exposure(s,previous,elapsed,part)
                previous=s
            stints.extend((lineup,*values) for lineup,values in part.items() if values[0]>=24)
            accepted+=1
        except (KeyError,ValueError,IndexError,TypeError) as exc:
            rejected.append(dict(game_id=gid,reason=str(exc)))
    ratings=adjusted_ratings(stints)
    return ratings,dict(requested=len(selected),accepted=accepted,stints=len(stints),players=len(ratings),
                        latest_date=selected[-1]['date'],rejected=rejected,
                        source_hashes={p.name:digest(p.read_bytes()) for p in (pbp,roster)})


def histories(schedule,players):
    games=[g for g in read(schedule)['games'] if g['status']=='final' and g['date']<=LAST]
    files=read(players/'manifest.json')['files']
    boxes={}
    hashes={}
    for item in files:
        if item['season'] not in (2024,2025,2026,2027):
            continue
        path=check_file(players,item,item['name'])
        boxes.update(box_rows(path))
        hashes[path.name]=item['sha256']
    dates=sorted({g['date'] for g in games if FIRST<=g['date']<=LAST})
    result={}
    for day in dates:
        people=defaultdict(list)
        rotations=defaultdict(list)
        used=[]
        for g in sorted(games,key=lambda g:(g['date'],g['game_id'])):
            if g['date']>=day or g['game_id'] not in boxes:
                continue
            teams=defaultdict(dict)
            for player,team,minutes,margin,points in boxes[g['game_id']]:
                player=str(player)
                people[player].append((g['season'],minutes,margin,points))
                teams[team][player]=minutes
            for team,values in teams.items():
                rotations[team].append(values)
            used.append(g['date'])
        result[day]=(people,rotations,max(used))
    return result,hashes,games


def normalize_minutes(weights,remaining):
    positive={pid:max(0,float(value)) for pid,value in weights.items()}
    budget=min(5*remaining,len(positive)*remaining)
    allocated={}
    while positive and budget>1e-10:
        total=sum(positive.values())
        if not total:
            break
        capped=[pid for pid,w in positive.items() if budget*w/total>remaining]
        if not capped:
            allocated.update({pid:budget*w/total for pid,w in positive.items()})
            break
        for pid in capped:
            allocated[pid]=remaining
            positive.pop(pid)
            budget-=remaining
    return allocated


class Context:
    def __init__(self,by_date,rapm):
        self.by_date=by_date
        self.rapm=rapm
        self.cache={}

    def rating(self,day,pid,config):
        decay,weight,window,_,ability=config
        k=(day,pid,decay,weight,window,ability)
        if k in self.cache:
            return self.cache[k]
        history=self.by_date[day][0].get(pid,[])
        def estimate(rows,season):
            totals=np.zeros(3)
            for year,minutes,margin,points in rows:
                totals+=np.array([minutes,margin,points])*(decay**(2027-year) if season else 1.)
            return np.array([36*totals[2],36*totals[1]])/(totals[0]+120.)
        r=(1-weight)*estimate(history,True)+weight*estimate(history[-window:],False)
        if ability=='points':
            r=r[:1]
        elif ability=='plus_minus':
            r=r[1:]
        elif ability=='rapm':
            r=np.array([self.rapm.get(pid,0.)])
        self.cache[k]=r
        return r

    def __call__(self,game,states):
        day=game['date']
        _,rotations,cutoff=self.by_date[day]
        if cutoff>=day:
            raise ValueError('Future player history')
        state=states[-1]
        remaining=(4-state['period'])*12
        elapsed=Counter()
        stints=defaultdict(lambda:np.zeros(2))
        for prev,current in zip(states,states[1:]):
            update_exposure(current,prev,elapsed,stints)
        known=bool(state['on_court'])
        variants={}
        for name,config in CONFIGS.items():
            if config is None:
                continue
            _,_,window,exposure,_=config
            side_values=[]
            for i,team in enumerate((game['home'],game['away'])):
                previous=rotations.get(team,[])[-window:]
                typical=Counter()
                for roster in previous:
                    typical.update(roster)
                typical={p:v/max(1,len(previous)) for p,v in typical.items()}
                active=set(state['on_court'][i]) if known else set()
                if exposure=='lineup' and active:
                    weights=dict.fromkeys(active,1.)
                elif exposure=='remaining':
                    weights={}
                    for pid in typical.keys()|active:
                        minutes=typical.get(pid,12.)
                        proportional=minutes*remaining/48
                        unused=max(0,min(remaining,minutes-elapsed[pid]))
                        # Use inferred minutes only when a lineup is available now.
                        weights[pid]=(.65*proportional+.35*unused if known else proportional)
                    weights=normalize_minutes(weights,remaining)
                else:
                    weights=typical
                width=2 if config[-1]=='both' else 1
                value=sum((w*self.rating(day,p,config) for p,w in weights.items()),np.zeros(width))/max(1,sum(weights.values()))
                side_values.append(value)
            variants[name]=[*((side_values[0]-side_values[1]).tolist()),int(known)]
        return dict(player_context=variants,history_through=cutoff)


def design(rows,name):
    return [{**r,'features':r['features'][:2]+r['player_context'].get(name,[])} for r in rows]


def probabilities(train,test,name):
    a,b=design(train,name),design(test,name)
    return fit(a,b,tuple(range(len(a[0]['features']))))[0]


def calibrate(method,history,p):
    if method=='raw' or len({r['game_id'] for r in history})<5 or len({r['y'] for r in history})<2:
        return p,False
    x=np.array([r['p'] for r in history])
    y=[r['y'] for r in history]
    w=sample_weight(history)
    if method=='platt':
        model=LogisticRegression(C=1.,solver='lbfgs')
        model.fit(logit(np.clip(x,1e-6,1-1e-6)).reshape(-1,1),y,sample_weight=w)
        return model.predict_proba(logit(np.clip(p,1e-6,1-1e-6)).reshape(-1,1))[:,1],True
    model=IsotonicRegression(y_min=.01,y_max=.99,out_of_bounds='clip')
    model.fit(x,y,sample_weight=w)
    return model.predict(p),True


def forward(rows):
    dates=sorted({r['date'] for r in rows})
    output=[]
    history=defaultdict(list)
    decisions=[]
    registered=None
    for index,day in enumerate(dates[1:],1):
        train=[r for r in rows if r['date']<day]
        test=[{**r,'predictions':{'market':r['p_market']}} for r in rows if r['date']==day]
        if max(r['date'] for r in train)>=day:
            raise ValueError('Chronological fit failure')
        fitted=[]
        for name in CONFIGS:
            p=probabilities(train,test,name)
            methods=CALIBRATORS if name=='reference' else ('raw',)
            for method in methods:
                calibrated,used=calibrate(method,history[name],p)
                key=name if method=='raw' else f'{name}_{method}'
                for r,value in zip(test,calibrated,strict=True):
                    r['predictions'][key]=float(value)
                if used:
                    fitted.append(key)
            # Retain only forecasts issued without this date's labels for later calibration.
            history[name].extend({**r,'p':float(value)} for r,value in zip(test,p,strict=True))
        if index==2:
            scores={name:evaluate(test,name) for name in test[0]['predictions'] if name!='market'}
            registered=min(scores,key=lambda name:(scores[name]['log_loss'],name))
            decisions.append(dict(selection_date=day,selection_scores=scores,chosen=registered,
                                  development_games=len({r['game_id'] for r in test})))
        elif index>=3:
            for r in test:
                r['predictions']['earlier_selected']=r['predictions'][registered]
            output.extend(test)
        decisions.append(dict(forecast_date=day,training_through=max(r['date'] for r in train),
                              calibrated=fitted))
    return output,decisions


def study(args):
    past,hashes,games=histories(args.schedule,args.players)
    rapm,rapm_receipt=prior_rapm(args.context,games)
    a=args.archive
    rows,gaps=collect(a,a/'prior.csv.gz',a/'books',{},context_features=Context(past,rapm))
    excluded={r['game_id'] for r in read(args.holdout)['rows']}
    prior=set(read(args.previous)['expanded_coverage_delay_scenarios']['5']['combined']['planned_games'])
    if {r['game_id'] for r in rows}&(excluded|prior):
        raise ValueError('Independent trading game overlap')
    predictions,decisions=forward(rows)
    if len(predictions)!=47:
        raise ValueError('Same checkpoint sample was not retained')
    models=list(predictions[0]['predictions'])
    scores={name:evaluate(predictions,name) for name in models}
    protocol=read(args.protocol)
    policy={**read(Path(protocol['intraday_rules'])),'entry_market_weight':'0','allow_intraday_sell':False,
            'execution_delay_seconds':3,'max_snapshot_depth_fraction':'0.10'}
    inputs=prepare(a,a/'prior.csv.gz',a/'boundaries.json',a/'books/hours',a/'pregame-quotes.json')
    base=[{**r,'predictions':{'raw_market':r['p_market'],'market_plus_score_time':r['p_market']}} for r in predictions]
    contracts,events,_=event_inputs(base,inputs,a/'summaries',protocol,policy)
    by_id={f"{r['game_id']}:q{r['period']}":r for r in predictions}
    trades={}
    for name in models:
        stream=[{**e,'prices':{'raw_market':by_id[e['id']]['p_market'],
                             'market_plus_score_time':by_id[e['id']]['predictions'][name]}}
                if e['kind']=='checkpoint' else e for e in events]
        v=candidate(stream,contracts,policy,'all_periods',False)
        trades[name]={k:x for k,x in v.items() if k!='checkpoint_decisions'}
        print(name,round(scores[name]['accuracy'],4),round(scores[name]['log_loss'],4),
              v['fills'],v['net_profit'],v['max_realized_drawdown'],flush=True)
    record(args.out,dict(scope='Earlier development sensitivity and nested calibration, not independent acceptance',
        config_columns=['season_decay','recent_weight','recent_appearances','exposure','ability'],
        configs=CONFIGS,decisions=decisions,scores=scores,trades=trades,predictions=predictions,
        player_source_hashes=hashes,rapm_receipt=rapm_receipt,gaps=gaps,policy=policy,orders_submitted=0,
        production_selection=None))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('archive','schedule','players','context','holdout','previous','protocol','out'):
        p.add_argument(name,type=Path)
    study(p.parse_args())
