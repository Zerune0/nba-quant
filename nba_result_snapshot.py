"""Acquire one dated public ESPN scoreboard and verify final scores from its saved bytes."""
import argparse
import json
from datetime import date, datetime, timezone
from pathlib import Path

from nba_games import ET, parse_time
from nba_identity import team_code
from sdv_data import read_public
from study_sources import digest, record, save


def url(day):
    return 'https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates='+day.strftime('%Y%m%d')+'&limit=100'


def finals(receipt_path):
    receipt=json.loads(receipt_path.read_bytes())
    day=date.fromisoformat(receipt['date'])
    raw=(receipt_path.parent/'scoreboard.json').read_bytes()
    if receipt['url']!=url(day) or digest(raw)!=receipt['sha256']:
        raise ValueError('Scoreboard source receipt mismatch')
    if not parse_time(receipt['requested_at'])<=parse_time(receipt['received_at'])<=datetime.now(timezone.utc):
        raise ValueError('Scoreboard receipt chronology mismatch')
    scoreboard=json.loads(raw)
    if len(scoreboard['events'])>=100 or not any(v.get('slug')=='nba' for v in scoreboard['leagues']):
        raise ValueError('Unverified NBA scoreboard scope')
    games=[]
    for ev in scoreboard['events']:
        comp,=ev['competitions']
        state=comp['status']['type']
        if not(state['state']=='post' and state['completed'] is True and state['name']=='STATUS_FINAL'):
            continue
        start=parse_time(ev['date'])
        if start.astimezone(ET).date()!=day or parse_time(comp['date'])!=start:
            raise ValueError('Final has conflicting game date')
        sides={s['homeAway']:s for s in comp['competitors']}
        scores={k:int(v['score']) for k,v in sides.items()}
        if set(scores)!={'home','away'} or scores['home']==scores['away'] or any(v.get('winner')!=(scores[k]>scores['away' if k=='home' else 'home']) for k,v in sides.items()):
            raise ValueError('Invalid final result')
        games.append(dict(game_id=str(ev['id']),date=day.isoformat(),start_utc=start.isoformat(),status='final',
                          home=team_code(sides['home']['team']['abbreviation']),away=team_code(sides['away']['team']['abbreviation']),
                          home_score=scores['home'],away_score=scores['away']))
    return dict(source='espn_scoreboard',completed_at_utc=receipt['received_at'],games=games)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('day',type=date.fromisoformat)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    started=datetime.now(timezone.utc).isoformat()
    raw=read_public(url(a.day),limit=8_000_000)
    received=datetime.now(timezone.utc).isoformat()
    save(a.out/'scoreboard.json',raw)
    record(a.out/'receipt.json',dict(source='espn_scoreboard',date=a.day.isoformat(),url=url(a.day),sha256=digest(raw),
           requested_at=started,received_at=received))
    print(f'finals={len(finals(a.out/"receipt.json")["games"])}')
