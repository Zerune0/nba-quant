"""Apply exported event models to a chronological JSONL stream for one NBA game."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import expit, logit, softmax

from nba_event_models import features
from nba_event_replay import replay


def predict(model, state, prior, quarter):
    window,weight,_=model['config']
    values=features(state,prior,window,weight,quarter)
    if model.get('use_possession'):
        t=state['seconds_left']
        left=t if quarter else t+max(0,4-state['period'])*720
        side=state['possession']
        values.extend((side,abs(side),side/np.sqrt(1+left/60)))
    x=np.asarray(values)
    z=np.asarray(model['coefficients']) @ ((x-model['mean'])/model['scale']) + model['intercept']
    if quarter:
        if model['classes']!=[0,1,2]:
            raise ValueError('Unexpected quarter model labels')
        return dict(zip(('away','tie','home'),softmax(z).tolist(),strict=True))
    if model['classes']!=[0,1]:
        raise ValueError('Unexpected game model labels')
    p=float(expit(z[0]))
    return dict(away=1-p,home=p)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('models',type=Path)
    p.add_argument('events',type=Path)
    p.add_argument('--pregame-home',type=float,required=True)
    a=p.parse_args()
    if not 0<a.pregame_home<1:
        p.error('Use a frozen pregame probability strictly between zero and one')
    game,quarter=[json.loads((a.models/f'{k}-selected-model.json').read_bytes()) for k in ('game','quarter')]
    with a.events.open() as source:
        for state in replay(json.loads(line) for line in source if line.strip()):
            prior=float(logit(a.pregame_home))
            period_probability=predict(quarter,state,prior,True) if state['seconds_left'] else None
            game_probability=predict(game,state,prior,False)
            if state['event_kind']=='end game' and state['score'][0]!=state['score'][1]:
                home=float(state['score'][0]>state['score'][1])
                game_probability=dict(home=home,away=1-home)
            print(json.dumps(dict(game_id=state['game_id'],sequence=state['sequence'],period=state['period'],
                seconds_left=state['seconds_left'],score=state['score'],period_score=state['period_score'],
                game=game_probability,quarter=period_probability)))
