"""Exploratory prequential feature ablations against same-time archived market prices."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from nba_early_market_features import collect,evaluate,fit,player_ratings,sample_weight,read
from nba_executable_entry_candidate import candidate
from nba_period_compare import prepare
from nba_score_time_execution_study import event_inputs
from study_sources import digest,record

FEATURES=('margin_scaled','remaining','lineup_prior','lineup_inferred',
          'current_player_top_share','current_player_live_share','scoring_player_coverage',
          'game_ppp_difference','quarter_ppp_difference','quarter_turnover_difference',
          'recent_points_difference','recent_rebound_difference')
GROUPS={'market':(), 'score_time':(0,1), 'player_only':(2,3,4,5,6),
        'possessions_only':(7,8,9,10,11), 'score_player':tuple(range(7)),
        'score_possessions':(0,1,7,8,9,10,11),'all_ridge':tuple(range(12)),
        'all_forest':tuple(range(12))}


def features(state,header,plays):
    competition,=header['competitions']
    sides={r['homeAway']:str(r['id']) for r in competition['competitors']}
    individual={sides[s]:Counter() for s in ('home','away')}
    for play in plays:
        team=str((play.get('team') or {}).get('id'))
        actors=play.get('participants') or []
        if play.get('scoringPlay') and team in individual and actors:
            player=actors[0].get('athlete',{}).get('id')
            if player and (play.get('scoreValue') or 0)>0:
                individual[team][str(player)]+=play['scoreValue']
    top=[]
    active=[]
    coverage=[]
    for i,side in enumerate(('home','away')):
        points=individual[sides[side]]
        total=max(1,state['score'][i])
        top.append(max(points.values(),default=0)/total)
        active.append(sum(points[p] for p in state['on_court'][i])/total if state['on_court'] else 0.)
        coverage.append(sum(points.values())/total)

    def possessions(row):
        # An event-count estimate, not exact NBA possession tracking.
        return max(1,row['field_goal_attempts']+.44*row['free_throw_attempts']
                   -row['offensive_rebounds']+row['turnovers'])

    def efficiency(rows):
        return rows[0]['points']/possessions(rows[0])-rows[1]['points']/possessions(rows[1])

    recent=state['recent_events']
    def recent_diff(keys):
        return sum(sum(e['home'].get(k,0)-e['away'].get(k,0) for k in keys) for e in recent)
    return [top[0]-top[1],active[0]-active[1],min(coverage),
            efficiency(state['game_stats']),efficiency(state['period_stats']),
            state['period_stats'][0]['turnovers']-state['period_stats'][1]['turnovers'],
            recent_diff(('points',)),recent_diff(('offensive_rebounds','defensive_rebounds'))]


def predict(train,test,name,columns):
    if name!='all_forest':
        return fit(train,test,columns)
    def array(rows):
        return np.array([r['features'] for r in rows])[:,list(columns)]
    baseline=np.array([r['p_market'] for r in train])
    target=np.array([r['y'] for r in train])-baseline
    model=RandomForestRegressor(n_estimators=128,max_depth=2,min_samples_leaf=8,
                                random_state=2410,n_jobs=1)
    model.fit(array(train),target,sample_weight=sample_weight(train))
    p=np.array([r['p_market'] for r in test])
    return np.clip(p+.5*model.predict(array(test)),.001,.999),model.get_params()


def forward(rows):
    dates=sorted({r['date'] for r in rows})
    result=[]
    folds=[]
    for day in dates[3:]:
        training=[r for r in rows if r['date']<day]
        test=[{**r,'predictions':{}} for r in rows if r['date']==day]
        params={}
        for name,columns in GROUPS.items():
            p,params[name]=predict(training,test,name,columns)
            for row,value in zip(test,p,strict=True):
                row['predictions'][name]=float(value)
        result.extend(test)
        folds.append(dict(date=day,train_through=max(r['date'] for r in training),
                          train_games=len({r['game_id'] for r in training}),parameters=params,
                          scores={name:evaluate(test,name) for name in GROUPS}))
    return result,folds


def study(args):
    ratings,sha=player_ratings(args.schedule,args.boxes,args.manifest)
    rows,gaps=collect(args.archive,args.archive/'prior.csv.gz',args.archive/'books',ratings,
                      extra_features=features)
    excluded={r['game_id'] for r in read(args.holdout)['rows']}
    prior_used=set(read(args.previous)['expanded_coverage_delay_scenarios']['5']['combined']['planned_games'])
    if {r['game_id'] for r in rows}&(excluded|prior_used):
        raise ValueError('Development inputs include reserved market cohorts')
    predictions,folds=forward(rows)
    if len(predictions)!=47:
        raise ValueError('Unexpected exploratory comparison coverage')
    score={name:evaluate(predictions,name) for name in GROUPS}
    protocol=read(args.protocol)
    policy={**read(Path(protocol['intraday_rules'])),'entry_market_weight':'0','allow_intraday_sell':False,
            'execution_delay_seconds':3,'max_snapshot_depth_fraction':'0.10'}
    a=args.archive
    inputs=prepare(a,a/'prior.csv.gz',a/'boundaries.json',a/'books/hours',a/'pregame-quotes.json')
    base_rows=[{**r,'predictions':{'raw_market':r['p_market'],'market_plus_score_time':r['predictions']['market']}}
               for r in predictions]
    contracts,events,_=event_inputs(base_rows,inputs,a/'summaries',protocol,policy)
    by_id={f"{r['game_id']}:q{r['period']}":r for r in predictions}
    trades={}
    for name in GROUPS:
        stream=[{**e,'prices':dict(raw_market=by_id[e['id']]['p_market'],
                                 market_plus_score_time=by_id[e['id']]['predictions'][name])}
                if e['kind']=='checkpoint' else e for e in events]
        r=candidate(stream,contracts,policy,'all_periods',False)
        trades[name]={k:v for k,v in r.items() if k!='checkpoint_decisions'}
    record(args.out,dict(scope='Exploratory prequential development ablation on previously examined dates',
        features=FEATURES,groups=GROUPS,folds=folds,forecast_scores=score,trades=trades,
        player_box_sha256=sha,source_boundary_sha256=digest((a/'boundaries.json').read_bytes()),
        gaps=gaps,predictions=predictions,policy=policy,selected_parameters=None,orders_submitted=0))
    for name in GROUPS:
        print(name,round(score[name]['log_loss'],4),round(score[name]['accuracy'],4),trades[name]['fills'],trades[name]['net_profit'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('archive','schedule','boxes','manifest','holdout','previous','protocol','out'):
        p.add_argument(name,type=Path)
    study(p.parse_args())
