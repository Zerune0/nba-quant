"""Score reconstructed pregame baselines against frozen predictions on a fixed cohort."""
import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path

from nba_forecast import EloState
from nba_forward_compare import reconcile
from nba_games import parse_time
from nba_walkforward_verify import scores
from study_sources import digest, record

PROTOCOL = Path(__file__).resolve().parent/'experiments/pregame-baseline-audit/protocol.json'


def load(p):
    return json.loads(p.read_bytes())


def confidence(rows, model):
    vals=[(max(r[model],1-r[model]),int((r[model]>=.5)==r['result'])) for r in rows]
    n=len(vals)
    if not n:
        return {'n':0}
    hit=sum(y for _,y in vals)
    rate=hit/n
    avg=sum(p for p,_ in vals)/n
    z=1.96
    mid=(rate+z*z/(2*n))/(1+z*z/n)
    radius=z*math.sqrt(rate*(1-rate)/n+z*z/(4*n*n))/(1+z*z/n)
    return dict(n=n,hits=hit,accuracy=rate,mean_confidence=avg,optimism=avg-rate,
                accuracy_wilson_95=[max(0,mid-radius),min(1,mid+radius)])


def audit(catalog, history, lock_path, snapshot_root):
    spec=load(PROTOCOL)
    lock=load(lock_path)
    cd=load(catalog)
    history_hash=digest(history.read_bytes())
    if (catalog.name!=spec['cohort_catalog'] or history_hash!=lock['history']['schedule/games.json']
            or digest(lock_path.read_bytes())!=cd['lock_sha256']):
        raise ValueError('Wrong cohort or training lock')
    train=[g for g in load(history)['games'] if g['status']=='final' and g['date']<=lock['trained']['last']]
    if len(train)!=lock['trained']['n']:
        raise ValueError('Training sample differs from lock')
    fixed=sum(g['home_score']>g['away_score'] for g in train)/len(train)
    files={digest(p.read_bytes()):p for p in snapshot_root.glob('*/schedule/games.json')}
    rows={}
    now=datetime.now(timezone.utc)
    for day,group in sorted(cd['dates'].items()):
        for item in group['batches']:
            anchor=catalog.parent/item['anchor']
            ledger=catalog.parent/item['ledger']
            receipt=catalog.parent/group['scoreboard']
            if load(anchor)['lock_sha256']!=cd['lock_sha256']:
                raise ValueError('Unexpected model lock')
            batch=reconcile(ledger,anchor,receipt,now)
            if batch['unresolved']:
                raise ValueError('Frozen games remain unsettled')
            for r in batch['rows']:
                gid=r['game_id']
                if gid in rows:
                    raise ValueError('Duplicate game')
                original=load(ledger/(gid+'.json'))
                sha=original['sources']['schedule/games.json']
                doc=load(files[sha])
                target,=[g for g in doc['games'] if g['game_id']==gid]
                cutoff=original['history_through']
                if (parse_time(doc['completed_at_utc'])>parse_time(original['issued_at'])
                        or cutoff>=day or target['status']!='scheduled'
                        or any(target[k]!=original[k] for k in ('date','start_utc','home','away'))):
                    raise ValueError('Invalid pregame snapshot identity or cutoff')
                past=[g for g in doc['games'] if g['date']<=cutoff and g['status']=='final']
                elo=EloState().fit(train+past).predict_home(target)
                rows[gid]=dict(r,date=day,elo=elo,fixed_home=fixed,history_through=cutoff,schedule_sha256=sha)
    if len(rows)!=spec['games']:
        raise ValueError('Unexpected cohort size')
    values=list(rows.values())
    methods=spec['models']
    bands=list(zip(spec['confidence_bins'],spec['confidence_bins'][1:]))
    calibration={}
    matched={}
    threshold=spec['high_confidence_threshold']
    for model in methods:
        def strength(r):
            return max(r[model],1-r[model])
        calibration[model]={f'{lo:.1f}-{hi:.1f}':confidence(
            [r for r in values if lo<=strength(r)<hi or (hi==1 and strength(r)==1)],model)
            for lo,hi in bands}
        high=[r for r in values if strength(r)>=threshold]
        calibration[model]['high']=confidence(high,model)
        matched[model]={m:scores(high,m) for m in methods} if high else {}
    return dict(protocol_sha256=digest(PROTOCOL.read_bytes()),catalog_sha256=digest(catalog.read_bytes()),
                training_schedule_sha256=history_hash,training_games=len(train),fixed_home=fixed,
                metrics={m:scores(values,m) for m in methods},calibration=calibration,
                matched_high_confidence_scores=matched,rows=values)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('catalog','history','lock','snapshot_root','out'):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    record(a.out,audit(a.catalog,a.history,a.lock,a.snapshot_root))
