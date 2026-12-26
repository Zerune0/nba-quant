"""Transfer sports-only chosen player weights to the earlier native-market cohort."""
import argparse
from pathlib import Path

import nba_player_market_sensitivity as player
from nba_early_market_features import collect, read
from study_sources import digest, record


def main(args):
    sports = read(args.sports)
    decay, weight, window = sports['chosen'].split('/')
    variants = {name:(float(decay),float(weight),int(window),exposure,'both')
                for name, exposure in [('joint_rotation','rotation'),('joint_remaining','remaining')]}
    # No market outcome is used to choose these two exposure variants.
    player.CONFIGS.clear()
    player.CONFIGS.update(variants)
    past, hashes, _ = player.histories(args.schedule,args.players)
    a = args.archive
    rows, gaps = collect(a,a/'prior.csv.gz',a/'books',{},context_features=player.Context(past,{}))
    old = read(args.forecasts)
    targets = {(r['game_id'],r['period']):r for r in old['predictions']}
    for day in sorted({r['date'] for r in old['predictions']}):
        train = [r for r in rows if r['date']<day]
        test = [r for r in rows if r['date']==day]
        for name in variants:
            p = player.probabilities(train,test,name)
            for r, value in zip(test,p,strict=True):
                target = targets[r['game_id'],r['period']]
                if target['y'] != r['y'] or target['p_market'] != r['p_market']:
                    raise ValueError('Market comparison sample changed')
                target['predictions'][name] = float(value)
    if any(not variants.keys() <= r['predictions'].keys() for r in targets.values()):
        raise ValueError('Missing comparable transfer prediction')
    record(args.out,{**old,'transfer':dict(configs=variants,sports_sha256=digest(args.sports.read_bytes()),
        forecasts_sha256=digest(args.forecasts.read_bytes()),player_hashes=hashes,gaps=gaps)})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('archive','schedule','players','sports','forecasts','out'):
        p.add_argument(name,type=Path)
    main(p.parse_args())
