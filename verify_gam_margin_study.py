"""Independently check saved probability scores and historical evaluation identity."""
import argparse
import gzip
import json
import math
from collections import defaultdict
from pathlib import Path

from study_sources import digest, record


def verify(folder, schedule):
    manifest=json.loads((folder/'results.json').read_bytes())
    source=schedule.read_bytes()
    if digest(source)!=manifest['schedule_sha256']:
        raise ValueError('Schedule hash mismatch')
    games={g['game_id'] for g in json.loads(source)['games'] if g['season']==2026 and g['status']=='final'}
    compressed=(folder/'predictions.json.gz').read_bytes()
    predictions=json.loads(gzip.decompress(compressed))
    checked={}
    for target,result in manifest['metrics'].items():
        rows=predictions[target]
        keys=[(r['game_id'],r['period'],r['checkpoint']) for r in rows]
        if len(keys)!=len(set(keys)) or not {g for g,_,_ in keys}<=games:
            raise ValueError('Duplicate checkpoint or unexpected game season')
        for stratum,scores in result['metrics'].items():
            grouped=defaultdict(list)
            for row in rows:
                if row['checkpoint']==stratum.split(':')[0] and (':' not in stratum or
                        (row['period']<=2 and abs(row['margin'])<=5)):
                    grouped[row['game_id']].append(row)
            for model,expected in scores['scores'].items():
                accuracy=loss=0.
                for checkpoints in grouped.values():
                    for row in checkpoints:
                        p=row['forecasts'][model]
                        y=row['label']
                        if (len(p)!=(2 if target=='game' else 3) or not 0<=y<len(p) or
                                any(not 0<=x<=1 for x in p) or abs(sum(p)-1)>1e-12):
                            raise ValueError('Invalid saved forecast')
                        accuracy+=(max(range(len(p)),key=p.__getitem__)==y)/len(checkpoints)
                        loss-=math.log(max(p[y],1e-15))/len(checkpoints)
                if (sum(map(len,grouped.values()))!=expected['events'] or len(grouped)!=expected['games']
                        or abs(loss/len(grouped)-expected['log_loss'])>1e-10
                        or abs(accuracy/len(grouped)-expected['accuracy'])>1e-10):
                    raise ValueError(f'Score mismatch for {target}/{stratum}/{model}')
            checked[f'{target}:{stratum}']=dict(games=len(grouped),states=sum(map(len,grouped.values())))
    return dict(checked=checked,season=2026,predictions_sha256=digest(compressed))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('folder','schedule','out'):
        parser.add_argument(key,type=Path)
    args=parser.parse_args()
    record(args.out,verify(args.folder,args.schedule))
