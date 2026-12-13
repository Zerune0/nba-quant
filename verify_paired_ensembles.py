"""Recompute selected ensemble and component scores from stored probabilities."""
import argparse
import gzip
import json
import math
from collections import defaultdict
from pathlib import Path

from study_sources import digest, record


def verify(folder, schedule):
    summary=json.loads((folder/'results.json').read_bytes())
    source=schedule.read_bytes()
    if digest(source)!=summary['schedule_sha256']:
        raise ValueError('Schedule hash mismatch')
    allowed={g['game_id'] for g in json.loads(source)['games'] if g['season']==2026 and g['status']=='final'}
    payload=(folder/'predictions.json.gz').read_bytes()
    forecasts=json.loads(gzip.decompress(payload))
    if ([(r['game_id'],r['period']) for r in forecasts['game']]!=
            [(r['game_id'],r['period']) for r in forecasts['next_period']]):
        raise ValueError('Target cohorts differ')
    all_checks={}
    for target,rows in forecasts.items():
        val=json.loads((folder/f'{target}-validation.json').read_bytes())
        result=summary['results'][target]
        chosen=min(val['pairs'],key=lambda pair:val['pairs'][pair]['validation']['log_loss'])
        if chosen!=val['selected_pair'] or chosen!=result['selected_pair']:
            raise ValueError('Ensemble selection does not match validation losses')
        members=list(val['single'])
        levels=2 if target=='game' else 3
        groups=defaultdict(list)
        seen=set()
        for row in rows:
            key=(row['game_id'],row['period'])
            if key in seen or key[0] not in allowed or not 1<=key[1]<=3:
                raise ValueError('Unexpected historical checkpoint')
            seen.add(key)
            groups[key[0]].append(row)
            for model in members:
                p=row[model]
                if (len(p)!=levels or not 0<=row['label']<levels or any(not 0<=v<=1 for v in p)
                        or abs(sum(p)-1)>1e-6):
                    raise ValueError('Invalid probabilities')
        def check(expected,prediction):
            hits=loss=0.
            for states in groups.values():
                for row in states:
                    p=prediction(row)
                    y=row['label']
                    hits+=(max(range(levels),key=p.__getitem__)==y)/len(states)
                    loss-=math.log(max(p[y],1e-15))/len(states)
            if (expected['events']!=len(rows) or expected['games']!=len(groups)
                    or abs(hits/len(groups)-expected['accuracy'])>1e-11
                    or abs(loss/len(groups)-expected['log_loss'])>1e-7):
                raise ValueError('Reported score differs from saved probabilities')
        for model in members:
            check(result['singles'][model],lambda r:r[model])
        for pair,entry in val['pairs'].items():
            first,second=pair.split('+')
            if entry['weight']!=min(entry['trials'],key=lambda trial:trial['log_loss'])['weight']:
                raise ValueError('Weight does not match validation trials')
            for variant,w in [('selected',entry['weight']),('equal_weight',.5)]:
                check(result['pairs'][pair][variant],lambda r:[w*a+(1-w)*b
                      for a,b in zip(r[first],r[second],strict=True)])
        all_checks[target]=dict(games=len(groups),states=len(rows),singles=len(members),pairs=len(val['pairs']))
    return dict(checks=all_checks,predictions_sha256=digest(payload),schedule_season=2026)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('folder','schedule','out'):
        p.add_argument(name,type=Path)
    args=p.parse_args()
    record(args.out,verify(args.folder,args.schedule))
