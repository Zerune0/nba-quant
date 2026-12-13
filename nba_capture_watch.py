"""Run one observable capture attempt with an exclusive lock and durable receipts."""
import argparse
import fcntl
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from nba_games import parse_time
from nba_live_events import poll
from study_sources import digest, record


def run(folder, models, possession, bundle, polls, interval):
    pregame = folder/'pregame.json'
    issue = json.loads(pregame.read_bytes())
    enrollment = json.loads((folder/'advanced-enrollment.json').read_bytes())
    started = datetime.now(timezone.utc)
    if (enrollment['game_id']!=issue['game_id']
            or enrollment['pregame_sha256']!=digest(pregame.read_bytes())
            or enrollment['lock_sha256']!=digest((bundle/'lock.json').read_bytes())):
        raise ValueError('Capture enrollment does not match the model or game')
    with (folder/'capture.guard').open('a') as guard:
        try:
            fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('Capture already active for this game')
        stamp = started.strftime('%Y%m%dT%H%M%S%fZ')
        attempt = folder/'attempts'/stamp
        record(attempt/'started.json',dict(game_id=issue['game_id'],pid=os.getpid(),at=started.isoformat(),
            scheduled_tip=issue['start_utc'],late_start=started>=parse_time(issue['start_utc']),
            interval_seconds=interval))
        try:
            poll(issue['game_id'],folder/'polls',models,possession,.5,pregame,polls,interval,bundle)
            last = sorted((folder/'polls').glob('*/observation.json'))[-1]
            result = json.loads(last.read_bytes())
            if 'final_score' not in result:
                raise RuntimeError('Capture left without terminal evidence')
        except BaseException as exc:
            record(attempt/'failed.json',dict(at=datetime.now(timezone.utc).isoformat(),
                error_type=type(exc).__name__,error=str(exc)))
            raise
        record(attempt/'finished.json',dict(at=datetime.now(timezone.utc).isoformat(),
            final_observation_sha256=digest(last.read_bytes())))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('folder','models','possession','bundle'):
        parser.add_argument(key,type=Path)
    parser.add_argument('--interval',type=int,default=15)
    parser.add_argument('--polls',type=int,default=960)
    args=parser.parse_args()
    if args.interval<15 or args.polls<2:
        parser.error('Capture needs at least two polls and a 15 second minimum interval')
    run(args.folder,args.models,args.possession,args.bundle,args.polls,args.interval)
