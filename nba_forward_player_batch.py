"""Collect a fixed same-game cohort and settle injury and lineup variants."""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from datetime import datetime, timezone

from nba_games import parse_time
from study_sources import digest, record

GAMES=('401937115','401937116')
DAY='2026-12-10'
EXPERIMENT=Path('experiments/forward-player-weight')


def read(path):
    return json.loads(path.read_bytes())


def run(out):
    if any(datetime.now(timezone.utc)>=parse_time(read(EXPERIMENT/g/'pregame.json')['start_utc'])
           for g in GAMES):
        raise ValueError('Start before both scheduled tips')
    out.mkdir(parents=True,exist_ok=True)
    jobs={}
    with open(out/'capture.log','ab',buffering=0) as log:
        for gid in GAMES:
            command=[sys.executable,'nba_live_events.py',gid,str(out/gid),
                     'experiments/in-game-v1','experiments/in-game-live']
            proc=subprocess.Popen(command+['--pregame-record',str(EXPERIMENT/gid/'pregame.json'),
                                          '--polls','480','--interval','30'],stdout=log,stderr=log)
            jobs[gid]=(proc,command)
        outcomes={gid:proc.wait() for gid,(proc,_) in jobs.items()}
    for attempt in range(5):
        score_root=out/f'final-scoreboard-{attempt+1}'
        fetched=subprocess.run([sys.executable,'nba_result_snapshot.py',DAY,str(score_root)])
        if fetched.returncode:
            time.sleep(30)
            continue
        for gid,(_,command) in jobs.items():
            target=EXPERIMENT/gid
            injury=target/'injury-settlement.json'
            if not injury.exists():
                subprocess.run([sys.executable,'nba_injury_forward.py','settle',str(target/'injury-prediction.json'),
                                str(score_root/'receipt.json'),str(injury)])
            live=target/'live-settlement.json'
            if outcomes[gid]==0 and not live.exists():
                subprocess.run(command+['--settle',str(score_root/'receipt.json'),str(live)])
        if all((EXPERIMENT/g/k).exists() for g in GAMES for k in ('injury-settlement.json','live-settlement.json')):
            break
        time.sleep(30)
    aggregate(outcomes)


def aggregate(exit_codes):
    rows={}
    for gid in GAMES:
        folder=EXPERIMENT/gid
        p=folder/'injury-settlement.json'
        q=folder/'live-settlement.json'
        rows[gid]=dict(capture_exit=exit_codes[gid],
            injury=read(p) if p.exists() else None,
            live=read(q)['layer_metrics'] if q.exists() else None,
            coverage=read(q)['coverage'] if q.exists() else None,
            settlement_hashes={k.name:digest(k.read_bytes()) for k in (p,q) if k.exists()})
    comparisons={}
    for stage in ('boundary-next_period','boundary-game','dynamic-current_period','dynamic-game'):
        scores=[r['live'][stage]['season_weight_comparison'] for r in rows.values()
                if r['live'] and 'season_weight_comparison' in r['live'].get(stage,{})]
        if scores:
            comparisons[stage]=dict(games=len(scores),families={
                k:{m:sum(r[k][m] for r in scores)/len(scores) for m in ('accuracy','brier','log_loss')}
                for k in ('old','period','player_equal','player_recent')})
    pregame=[r['injury']['scores'] for r in rows.values() if r['injury']]
    pregame_summary={k:dict(n=len(pregame),hits=sum(v[k]['hits'] for v in pregame),
        log_loss=sum(v[k]['log_loss'] for v in pregame)/len(pregame),
        brier=sum(v[k]['brier'] for v in pregame)/len(pregame))
        for k in ('old','injury_minutes')} if pregame else {}
    record(EXPERIMENT/'batch-summary.json',dict(games=rows,live_paired=comparisons,pregame_paired=pregame_summary))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    run(p.parse_args().out)
