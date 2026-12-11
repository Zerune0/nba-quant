"""Archive dated public NBA final scoreboards and their game-level play-by-play."""
import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from urllib.error import URLError

from nba_live_events import URL, normalize
from nba_identity import team_code
from nba_result_snapshot import finals, url
from sdv_data import read_public
from study_sources import digest, record, save


def archive_scoreboard(day, folder):
    receipt=folder/'receipt.json'
    if not receipt.exists():
        started=datetime.now(timezone.utc).isoformat()
        raw=read_public(url(day),limit=8_000_000)
        observed=datetime.now(timezone.utc).isoformat()
        save(folder/'scoreboard.json',raw)
        record(receipt,dict(source='espn_scoreboard',date=day.isoformat(),url=url(day),
            sha256=digest(raw),requested_at=started,received_at=observed))
    return finals(receipt)['games']


def archive_game(game, folder):
    gid=game['game_id']
    source=folder/'source.json'
    receipt=folder/'receipt.json'
    if not receipt.exists():
        raw=read_public(URL+gid,limit=12_000_000)
        save(source,raw)
        record(receipt,dict(game_id=gid,source_url=URL+gid,
            observed_at=datetime.now(timezone.utc).isoformat(),sha256=digest(raw)))
    raw=source.read_bytes()
    meta=json.loads(receipt.read_bytes())
    if meta['sha256']!=digest(raw) or meta['source_url']!=URL+gid:
        raise ValueError('Source archive hash or URL mismatch')
    data=json.loads(raw)
    events=data['plays']
    terminal=[game['home_score'],game['away_score']]
    detail=dict(game_id=gid,date=game['date'],source_sha256=meta['sha256'],
        observed_at=meta['observed_at'],expected_final=terminal,event_count=len(events),
        substitutions_by_period=Counter(e['period']['number'] for e in events if e['type']['text']=='Substitution'))
    try:
        status,start,teams,states,_,final=normalize(raw,gid)
        if (not status['completed'] or list(final)!=terminal or start.isoformat()!=game['start_utc']
                or any(team_code(teams[k])!=game[k] for k in ('home','away'))):
            raise ValueError('Summary differs from dated final scoreboard')
        period_scores={s['period']:s['period_score'] for s in states if not s['seconds_left']}
        if set(period_scores)!=set(range(1,states[-1]['period']+1)) or states[-1]['seconds_left']:
            raise ValueError('Incomplete period finishes')
        detail.update(status='verified',period_scores=period_scores,
            score_corrections=sum(s['score_correction'] for s in states))
    except (ValueError,KeyError,IndexError,TypeError) as exc:
        detail.update(status='quarantined',reason=str(exc))
    return detail


def run(first,last,out):
    if first>last or (last-first).days>14:
        raise ValueError('Choose a bounded date range')
    games={}
    for offset in range((last-first).days+1):
        day=first+timedelta(days=offset)
        for g in archive_scoreboard(day,out/'scoreboards'/day.isoformat()):
            if g['game_id'] in games:
                raise ValueError('Duplicate game across dated scoreboards')
            games[g['game_id']]=g
    def fetch(game):
        try:
            return archive_game(game,out/'games'/game['game_id'])
        except (URLError,TimeoutError,ValueError,KeyError) as exc:
            return dict(game_id=game['game_id'],date=game['date'],status='failed',reason=str(exc))
    with ThreadPoolExecutor(max_workers=2) as workers:
        rows=list(workers.map(fetch,games.values()))
    verified=[r for r in rows if r['status']=='verified']
    record(out/'manifest.json',dict(mode='retrospective',first=first.isoformat(),last=last.isoformat(),
        scoreboards=len(range((last-first).days+1)),counts=Counter(r['status'] for r in rows),
        verified_events=sum(r['event_count'] for r in verified),
        verified_substitutions=sum(sum(r['substitutions_by_period'].values()) for r in verified),games=rows))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('first',type=date.fromisoformat)
    p.add_argument('last',type=date.fromisoformat)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    run(a.first,a.last,a.out)
