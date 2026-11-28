"""Join an observed injury feed to prior-game lineups for upcoming matchups. No retrospective injury imputation."""
import argparse
import json
import re
from collections import defaultdict
from datetime import timedelta
from pathlib import Path

import pyarrow.parquet as pq

from nba_games import ET, parse_time
from nba_identity import team_code
from study_features import verified_bytes
from study_sources import digest, record


def athlete_id(athlete):
    for link in athlete.get('links',[]):
        if 'playercard' in link.get('rel',[]):
            m=re.fullmatch(r'https://www\.espn\.com/nba/player/_/id/(\d+)(?:/[^?]*)?',link['href'])
            if m:
                return int(m.group(1))
    return None


def join(root,snapshot,out):
    receipt=json.loads((snapshot/'receipt.json').read_bytes())
    entry=receipt['injuries']
    asof=parse_time(entry['received_at'])
    injuries=json.loads(verified_bytes(snapshot/'injuries.json',entry['sha256']))
    if parse_time(injuries['timestamp'])>asof:
        raise ValueError('Injury feed timestamp in future')
    rows=[]
    by_player={}
    for group in injuries['injuries']:
        for r in group['injuries']:
            player=r['athlete']
            team=team_code(player.get('team',{}).get('abbreviation'))
            pid=athlete_id(player)
            published=parse_time(r['date'])
            if published>asof:
                raise ValueError('Individual injury update in future')
            line=dict(player_id=pid,name=player['displayName'],team=team,status=r['status'],
                      reported_at=published.isoformat(),available_here_at=asof.isoformat(),source_id=r['id'])
            rows.append(line)
            key=(team,pid)
            if pid is not None and (key not in by_player or by_player[key]['reported_at']<line['reported_at']):
                by_player[key]=line
    schedule=json.loads((root/'schedule/games.json').read_bytes())
    players=json.loads((root/'players/manifest.json').read_bytes())
    if max(parse_time(schedule['completed_at_utc']),parse_time(players['fetched_at']))>asof:
        raise ValueError('Historical data arrived after injury observation')
    upcoming=[g for g in schedule['games'] if g['status']=='scheduled' and asof<parse_time(g['start_utc'])<=asof+timedelta(hours=24)]
    prior=defaultdict(list)
    day=asof.astimezone(ET).date().isoformat()
    for g in sorted(schedule['games'],key=lambda g:g['date']):
        if g['date']<day and g['status']=='final':
            for t in ('home','away'):
                prior[(g[t],g['season'])].append(g['game_id'])
    views=[]
    needed={id_ for g in upcoming for t in ('home','away') for id_ in prior[(g[t],g['season'])][-3:]}
    boxes=defaultdict(dict)
    cols=['game_id','team_abbreviation','athlete_id','athlete_display_name','athlete_position_abbreviation','starter','minutes']
    for f in players['files']:
        if f['season'] not in {g['season'] for g in upcoming}:
            continue
        path=root/'players'/f['name']
        verified_bytes(path,f['sha256'])
        for r in pq.read_table(path,columns=cols).to_pylist():
            gid=str(r['game_id'])
            if gid in needed and r['athlete_id'] is not None:
                boxes[gid,team_code(r['team_abbreviation'])][r['athlete_id']]=r
    for g in upcoming:
        for side in ('home','away'):
            team=g[side]
            ids=prior[team,g['season']][-3:]
            if not ids:
                continue
            athletes=[]
            for pid,r in boxes[ids[-1],team].items():
                mins=sum((boxes[i,team].get(pid,{}) .get('minutes') or 0) for i in ids)/len(ids)
                injury=by_player.get((team,pid))
                athletes.append(dict(player_id=pid,name=r['athlete_display_name'],position=r['athlete_position_abbreviation'],
                                     prior_starter=r['starter'],expected_minutes_unadjusted=mins,
                                     reported_status=injury['status'] if injury else None))
            views.append(dict(game_id=g['game_id'],tipoff=g['start_utc'],team=team,prior_game_ids=ids,
                              projected_rotation=sorted(athletes,key=lambda x:-x['expected_minutes_unadjusted'])))
    record(out/'availability.json',dict(asof=asof.isoformat(),injury_feed_sha256=entry['sha256'],injuries=rows,
            team_views=views,definition='未列出表示未知；上场首发和三场均值为估计。伤病快照不改写锁定模型。'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('data','snapshot','out'):
        p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    join(a.data,a.snapshot,a.out)
