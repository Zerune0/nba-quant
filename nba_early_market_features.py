"""Earlier-only test of basketball information beyond the Polymarket midpoint."""
import argparse
import hashlib
import json
from collections import Counter, defaultdict
from datetime import timedelta
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

from nba_event_replay import replay
from nba_games import parse_time
from nba_live_events import normalize
from nba_paper import contracts
from nba_three_layer_live import starters
from study_sources import digest, record

FIT_END = '2026-10-29'
FIRST, LAST = '2026-10-27', '2026-11-01'
MODELS = {'market':(), 'score_time':(0,1), 'score_time_lineup':(0,1,2,3)}


def read(path):
    return json.loads(path.read_bytes())


def player_ratings(schedule, boxes, manifest):
    import pyarrow.parquet as pq

    games = {g['game_id'] for g in read(schedule)['games']
             if g['status']=='final' and g['date']<FIRST and g['season']==2026}
    item, = [r for r in read(manifest)['files'] if r['season']==2026 and r['name']==boxes.name]
    with boxes.open('rb') as handle:
        sha = hashlib.file_digest(handle,'sha256').hexdigest()
    if sha!=item['sha256']:
        raise ValueError('Prior-season player archive hash mismatch')
    minutes,points = Counter(),Counter()
    for row in pq.read_table(boxes,columns=['game_id','athlete_id','minutes','points']).to_pylist():
        if str(row['game_id']) in games and row['athlete_id'] and (row['minutes'] or 0)>0:
            player=str(row['athlete_id'])
            minutes[player]+=row['minutes']
            points[player]+=row['points'] or 0
    return {pid:36*((points[pid]+18)/(value+40)-.45) for pid,value in minutes.items()},sha


def states(raw, gid, last_index, ratings):
    data = json.loads(raw)
    src = data['plays'][:last_index+1]
    header = data['header']
    match, = header['competitions']
    truncated = dict(data,plays=src,header={**header,'competitions':[{**match,'status':{'type':{'state':'in'}}}]})
    _,_,_,_,plays,_=normalize(json.dumps(truncated),gid)
    for row,event in zip(plays,src,strict=True):
        ids = [str(x['athlete']['id']) for x in event.get('participants',[]) if x.get('athlete',{}).get('id')]
        row.update(athlete_id_1=ids[0] if ids else None,athlete_id_2=ids[1] if len(ids)>1 else None)
    return list(replay(plays,starters(data),ratings,allow_score_corrections=True,
                       recover_lineups=True,actor_evidence=True))


def collect(archive, predictions, book_dir, ratings, *, extra_features=None, context_features=None):
    finals = {g['game_id']:g for g in read(archive/'independent-finals.json')['games']}
    if not finals or any(not FIRST<=g['date']<=LAST for g in finals.values()):
        raise ValueError('Inputs exceed the pre-registered earlier sample')
    teams = defaultdict(dict)
    for item in contracts(archive,predictions)[0].values():
        gid=item['game_id']
        if item['settled_at']:
            side='home' if item['team']==finals[gid]['home'] else 'away'
            teams[gid][side]=item
    books=defaultdict(list)
    for file in sorted((book_dir/'hours').glob('*.json')):
        for row in read(file)['rows']:
            books[row['game_id'],row['period']].append(row)
    rows=[]
    gaps=[]
    receipt = read(archive/'boundaries.json')
    if len(receipt['rows'])!=len(finals) or {g['game_id'] for g in receipt['rows']}!=set(finals):
        raise ValueError('Boundary receipts do not match the early-only finals')
    for g in receipt['rows']:
        gid=g['game_id']
        if not g.get('checkpoints') or len(teams[gid])!=2:
            gaps.append(dict(game_id=gid,reason='boundary_or_settlement_missing'))
            continue
        raw=(archive/'summaries'/f'{gid}.json').read_bytes()
        if digest(raw)!=g['sha256']:
            raise ValueError('Early play-by-play differs from checked source')
        try:
            full=states(raw,gid,g['checkpoints'][-1]['index'],ratings)
        except ValueError as exc:
            gaps.append(dict(game_id=gid,reason=str(exc)))
            continue
        for q in g['checkpoints']:
            period=q['period']
            at=parse_time(q['source_at'])+timedelta(seconds=5)
            last={}
            for book in sorted(books[gid,period],key=lambda b:(b['at'],b['source_at'],b['file'],b['ordinal'])):
                if parse_time(book['at'])<at:
                    last[book['token']]=book
            for side in ('home','away'):
                book=last.get(teams[gid][side]['token'])
                if not book or not book['valid'] or not timedelta(0)<=at-parse_time(book['source_at'])<=timedelta(seconds=15):
                    continue
                fair=(book['bids'][-1][0]+book['asks'][0][0])/2
                home=fair if side=='home' else 1-fair
                state=full[q['index']]
                if state['seconds_left'] or state['period']!=period or tuple(q['score'])!=state['score']:
                    raise ValueError('State differs from ESPN period checkpoint')
                remaining=(4-period)*720
                margin=state['score'][0]-state['score'][1]
                known=bool(state['on_court'])
                vector=[margin/np.sqrt(remaining/60),remaining/2160,
                        state['lineup_margin'] if known else 0,int(known)]
                if extra_features:
                    data=json.loads(raw)
                    vector.extend(extra_features(state,data['header'],data['plays'][:q['index']+1]))
                extra={}
                if context_features:
                    extra=context_features(finals[gid],full[:q['index']+1])
                rows.append(dict(game_id=gid,date=finals[gid]['date'],period=period,
                                 y=int(teams[gid]['home']['payout']),p_market=home,
                                 features=vector,
                                 score=list(state['score']),lineup=state['on_court'],
                                 book_file=book['file'],book_ordinal=book['ordinal'],**extra))
                break
            else:
                gaps.append(dict(game_id=gid,period=period,reason='fresh_market_missing'))
    return rows,gaps


def sample_weight(rows):
    counts=Counter(r['game_id'] for r in rows)
    return np.array([1/counts[r['game_id']] for r in rows])


def fit(train,test,cols):
    baseline=np.array([r['p_market'] for r in test])
    if not cols:
        return baseline,{}
    x=np.array([r['features'] for r in train])[:,list(cols)]
    xt=np.array([r['features'] for r in test])[:,list(cols)]
    mean=x.mean(axis=0)
    scale=x.std(axis=0)
    scale[scale==0]=1
    x=(x-mean)/scale
    target=np.array([r['y'] for r in train])
    offset=logit([r['p_market'] for r in train])
    weights=sample_weight(train)

    def objective(beta):
        z=offset+x@beta
        loss=np.sum(weights*(np.logaddexp(0,z)-target*z))+np.sum(beta*beta)/2
        grad=x.T@(weights*(expit(z)-target))+beta
        return loss,grad

    result=minimize(objective,np.zeros(len(cols)),jac=True,method='BFGS')
    if not result.success:
        raise ValueError(f'Earlier model fit failed: {result.message}')
    return expit(logit(baseline)+(xt-mean)/scale@result.x),dict(coefficients=result.x.tolist(),
                                                              mean=mean.tolist(),scale=scale.tolist())


def evaluate(rows,key):
    if not rows:
        return None
    y=np.array([r['y'] for r in rows])
    p=np.clip([r['predictions'][key] for r in rows],1e-12,1-1e-12)
    weights=sample_weight(rows)
    return dict(games=len({r['game_id'] for r in rows}),checkpoints=len(rows),
                log_loss=float(np.average(-y*np.log(p)-(1-y)*np.log1p(-p),weights=weights)),
                brier=float(np.average((p-y)**2,weights=weights)),
                accuracy=float(np.average((p>=.5)==y,weights=weights)))


def run(args):
    ratings,sha=player_ratings(args.schedule,args.boxes,args.manifest)
    rows,gaps=collect(args.archive,args.predictions,args.books,ratings)
    train=[r for r in rows if r['date']<=FIT_END]
    test=[r for r in rows if r['date']>FIT_END]
    if not train or not test or set(r['game_id'] for r in train)&set(r['game_id'] for r in test):
        raise ValueError('Earlier chronological train/test split invalid')
    specs={}
    for name,cols in MODELS.items():
        p,specs[name]=fit(train,test,cols)
        for r,value in zip(test,p,strict=True):
            r.setdefault('predictions',{})[name]=float(value)
    results={name:evaluate(test,name) for name in MODELS}
    groups={state:{name:evaluate([r for r in test if bool(r['lineup'])==known],name)
                   for name in MODELS} for state,known in (('lineup_inferred',True),('lineup_unknown',False))}
    record(args.output,dict(fit_through=FIT_END,validation_dates=[test[0]['date'],test[-1]['date']],
                           training_games=len({r['game_id'] for r in train}),training_checkpoints=len(train),
                           ridge_penalty=1,player_box_sha256=sha,
                           rating='2025-26 scoring per 36 shrunk by 40 minutes at 0.45 pts/min',
                           feature_order=['score_margin/sqrt(remaining_minutes)','remaining_fraction',
                                          'lineup_rating_difference','lineup_inferred'],
                           models=specs,score=results,by_lineup=groups,gaps=gaps,test=test))
    print(results,groups)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('archive','predictions','books','schedule','boxes','manifest','output'):
        p.add_argument(name,type=Path)
    run(p.parse_args())
