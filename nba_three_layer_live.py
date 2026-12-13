"""Freeze as-of player context and apply the exported three-layer models to live prefixes."""
import argparse
import json
from collections import Counter, defaultdict, deque
from pathlib import Path

import numpy as np
from scipy.special import expit, logit, softmax

from nba_event_models import features
from nba_event_predict import predict
from nba_event_replay import COUNTS, replay
from nba_games import parse_time
from nba_three_layer import accumulate, box_rows, build, player_features, rating
from study_sources import digest, record


def freeze(history, context, current, pregame, archive, out, expanded=False, depth_lock=None):
    frozen=json.loads(pregame.read_bytes())
    side=(frozen['home'],frozen['away'])
    cutoff=frozen['history_through']
    schedule=current/'schedule/games.json'
    manifest=current/'players/manifest.json'
    for p in (schedule,manifest):
        if digest(p.read_bytes())!=frozen['sources'][str(p.relative_to(current))]:
            raise ValueError('Current archive differs from frozen pregame source')
    current_doc=json.loads(schedule.read_bytes())
    boxes_doc=json.loads(manifest.read_bytes())
    if cutoff>=frozen['date'] or any(parse_time(t)>parse_time(frozen['issued_at']) for t in
         [current_doc['completed_at_utc'],boxes_doc['fetched_at'],*(f['updated_at'] for f in boxes_doc['files'])]):
        raise ValueError('Current player archive exceeds pregame cutoff')
    box=boxes_doc['files'][0]
    box_path=current/'players'/box['name']
    if digest(box_path.read_bytes())!=box['sha256']:
        raise ValueError('Current player box hash differs')
    state={}
    _,_,historical=build(history/'schedule/games.json',context,history/'players',archive,live_state=state,expanded=expanded)
    totals=state['totals']
    season=defaultdict(lambda:np.zeros(3))
    rotations=defaultdict(lambda:deque(maxlen=5))
    rows=box_rows(box_path)
    games=sorted((g for g in current_doc['games'] if g['status']=='final' and g['date']<=cutoff),
                 key=lambda g:(g['date'],g['game_id']))
    for game in games:
        minutes=defaultdict(dict)
        for line in rows[game['game_id']]:
            accumulate(totals,line)
            accumulate(season,line)
            pid,team,mins,*_=line
            minutes[team][pid]=mins
        for team in (game['home'],game['away']):
            rotations[team].append(minutes[team])
    model_dir=Path(__file__).resolve().parent/'experiments'/('expanded-player-history' if expanded else 'three-layer')
    models={p.stem:json.loads(p.read_bytes()) for p in sorted(model_dir.glob('*-model.json'))}
    if len(models)!=(16 if expanded else 12):
        raise ValueError('Three-layer weight archive incomplete')
    period={}
    for q in range(2,16):
        h,a=(state['period_history'][team,q] for team in side)
        period[str(q)]=float(h[0]/(10+h[1])-a[0]/(10+a[1]))
    variants={}
    if expanded:
        banks={}
        for selection in sorted(model_dir.glob('*-selection.json')):
            key=selection.name.removesuffix('-selection.json')
            decay=json.loads(selection.read_bytes())['player']['decay']
            if decay not in banks:
                weighted=defaultdict(lambda:np.zeros(3))
                for year, ratings in state['year_totals'].items():
                    for pid,values in ratings.items():
                        weighted[pid]+=values*decay**(2027-year)
                for pid,values in season.items():
                    weighted[pid]+=values
                banks[decay]=dict(projected=player_features(side,weighted,season,rotations).tolist(),
                    ratings={str(pid):np.r_[rating(pid,weighted),rating(pid,season)].tolist() for pid in sorted(weighted)})
            variants[key]=dict(decay=decay,**banks[decay])
    depth={}
    if depth_lock is not None:
        from nba_depth_live import context_for_game
        depth['depth']=context_for_game(depth_lock,current,pregame)
    record(out,dict(player_variants=variants,pregame_sha256=digest(pregame.read_bytes()),cutoff=cutoff,game_id=frozen['game_id'],
        projected=player_features(side,totals,season,rotations).tolist(),
        ratings={str(pid):np.r_[rating(pid,totals),rating(pid,season)].tolist() for pid in sorted(totals)},
        period=period,models=models,historical_hashes=historical,current_box_sha256=box['sha256'],
        historical_period_context='Validated sampled games ending 2026; no 2027 team-period results used',**depth))


def starters(data):
    sides={}
    for group in data.get('boxscore',{}).get('players',[]):
        team=str(group['team']['id'])
        players={str(p['athlete']['id']) for stat in group['statistics'] for p in stat['athletes'] if p.get('starter')}
        if len(players)==5:
            sides[team]=players
    if len(sides)!=2 or len(set.union(*sides.values()))!=10:
        return {}
    return sides


def distribution(model, x):
    z=np.asarray(model['coef']) @ ((np.asarray(x)-model['mean'])/model['scale'])+model['intercept']
    if model['classes']==[0,1]:
        p=float(expit(z[0]))
        return {'away':1-p,'home':p}
    if model['classes']!=[0,1,2]:
        raise ValueError('Unexpected model label order')
    return dict(zip(('away','tie','home'),softmax(z).tolist(),strict=True))


def forecast(raw, source, model_context, prior, old_models, advanced=None):
    # Rebuild solely from this receipt's payload. Later replies cannot repair earlier forecasts.
    data=json.loads(raw)
    enriched=[]
    for state,event in zip(source,data.get('plays',[]),strict=True):
        ids=[str(p['athlete']['id']) for p in event.get('participants',[]) if p.get('athlete',{}).get('id')]
        enriched.append(dict(state,athlete_id_1=ids[0] if ids else None,athlete_id_2=ids[1] if len(ids)>1 else None))
    states=list(replay(enriched,starters(data),allow_score_corrections=True,recover_lineups=True,
                       actor_evidence=bool(model_context.get('player_variants'))))
    s=states[-1]
    q,t=s['period'],s['seconds_left']
    known=s['on_court']
    result=dict(lineup='confirmed' if known else 'unknown',prediction={})
    weights=model_context['models']
    if known:
        result['on_court']=known
    if t:
        stage='dynamic'
        team=[prior,q,t/720]
        period=features(s,prior,5,.5,True)+[s['score'][0]-s['score'][1]]
        if known:
            h,a=(sum((np.asarray(model_context['ratings'].get(pid,[0.]*4)) for pid in side),start=np.zeros(4))/5
                 for side in known)
            player=(h-a).tolist()
        else:
            player=None
        targets=('game','current_period')
    else:
        ends={}
        for row in states:
            if not row['seconds_left'] and row['event_kind']=='end period':
                ends.setdefault(row['period'],row)
        if q not in ends or any(i not in ends for i in range(1,q+1)) or (q>=4 and s['score'][0]!=s['score'][1]):
            return result
        stage='boundary'
        team=[prior,q,max(0,4-q)]
        margins=[ends[i]['period_score'][0]-ends[i]['period_score'][1] for i in range(1,q+1)]
        period=features(s,prior,5,.5,False)+[model_context['period'].get(str(q+1),0.),*((margins+[0]*4)[:4])]
        player=model_context['projected']
        result['next_period']=q+1
        result['rotation']='prior-game estimate'
        targets=('game','next_period')
    result['stage']=stage
    for target in targets:
        family=result['prediction'][target]={}
        variant=model_context.get('player_variants',{}).get(f'{stage}-{target}')
        if variant and player is not None:
            if stage=='boundary':
                recent=variant['projected']
            else:
                h,a=(sum((np.asarray(variant['ratings'].get(pid,[0.]*4)) for pid in side),
                         start=np.zeros(4))/5 for side in known)
                recent=(h-a).tolist()
            family['player_recent']=distribution(weights[f'{stage}-{target}-player-model'],team+period+recent)
            family['player_equal']=distribution(weights[f'{stage}-{target}-player_equal-model'],team+period+player)
        elif player is not None and not variant:
            family['player']=distribution(weights[f'{stage}-{target}-player-model'],team+period+player)
        family['team']=distribution(weights[f'{stage}-{target}-team-model'],team)
        family['period']=distribution(weights[f'{stage}-{target}-period-model'],team+period)
        old_target='game' if target=='game' else 'quarter'
        old_state=s
        if target=='next_period':
            # Ask the old current-period model at a hypothetical zero-to-zero opening.
            old_state=dict(s,period=q+1,seconds_left=720 if q<4 else 300,period_score=(0,0),
                period_stats=[dict.fromkeys(COUNTS,0) for _ in range(2)],recent_events=[],possession=0)
        family['old']=predict(old_models[old_target,'selected'],old_state,prior,old_target=='quarter')
    if advanced and stage=='boundary':
        depth_context=model_context.get('depth',{})
        if depth_context.get('blend'):
            if q<=3:
                from nba_blend_live import predict as predict_blend
                from nba_depth_live import feature_blocks, predictions
                result['advanced']=predictions(*advanced,s,prior,depth_context)
                result['advanced']['next_period']=predict_blend(*advanced,
                    feature_blocks(s,prior,depth_context,'next_period'),s['recent_events'])
            return result
        from nba_advanced_period_live import predict_boundary
        result['advanced']=predict_boundary(*advanced,team+period,
            model_context['player_variants'],s['recent_events'])
        for target,labels in [('game',('away','home')),('next_period',('away','tie','home'))]:
            old=result['prediction'][target]['player_recent']
            result['advanced'][target]['original_logistic']=[old[label] for label in labels]
        if 'depth' in model_context:
            from nba_depth_live import predictions
            depth=predictions(*advanced,s,prior,model_context['depth'])
            depth['next_period']['gru']=result['advanced']['next_period']['gru']
            result['advanced']=depth
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('history','context','current','pregame','archive','out'):
        p.add_argument(k,type=Path)
    p.add_argument('--expanded',action='store_true')
    p.add_argument('--depth-lock',type=Path)
    a=p.parse_args()
    freeze(a.history,a.context,a.current,a.pregame,a.archive,a.out,a.expanded,a.depth_lock)
