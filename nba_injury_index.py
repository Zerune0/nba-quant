"""Read official report headers, join by date and both teams, enforce the decision cutoff."""
import argparse
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path

from nba_games import ET, parse_time
from nba_identity import TEAM_NAMES, team_code
from study_sources import digest, record

STATUSES = {'Available','Probable','Questionable','Doubtful','Out'}
STAMP = re.compile(r'Injury\s*Report:\s*(\d{2}/\d{2}/\d{2}\s+\d{1,2}:\d{2}\s+[AP]M)')
TEAM_SUFFIXES = {v.replace(' ','').lower():k for k,v in TEAM_NAMES.items()}


def decision_eligible(published, start):
    return published <= start - timedelta(minutes=60)


def parse_report(path, entry, schedule):
    import pdfplumber
    if digest(path.read_bytes())!=entry['sha256']:
        raise ValueError('PDF hash mismatch')
    observations=[]
    day=match=team=None
    published=None
    with pdfplumber.open(path) as pdf:
        for number,page in enumerate(pdf.pages,1):
            words=page.extract_words(x_tolerance=1)
            header=' '.join(w['text'] for w in words if w['top']<68)
            match_stamp=STAMP.search(header)
            if not match_stamp:
                raise ValueError(f'{path.name} page {number}: missing report header')
            stamp=datetime.strptime(match_stamp[1],'%m/%d/%y %I:%M %p').replace(tzinfo=ET)
            if (published and stamp!=published) or stamp.date().isoformat()!=entry['day']:
                raise ValueError('Conflicting report date/time')
            published=stamp
            if number==1:
                # Locate the seven columns using the first page header. Later pages repeat
                # only the timestamp. Their body can start at y=80, above the first header.
                headings=[w for w in words if 80<w['top']<120]
                starts=[]
                for prefix in ('Game','Matchup','Team','Player','Current','Reason'):
                    matches=[w['x0'] for w in headings if w['text'].startswith(prefix)]
                    starts.extend(sorted(matches) if prefix=='Game' else matches[:1])
                if len(starts)!=7 or starts!=sorted(starts):
                    raise ValueError(f'{path.name}: unrecognized report columns {starts}')
                header_top=max(w['top'] for w in headings)
            body=sorted((w for w in words if (header_top+3 if number==1 else 68)<w['top']<page.height-38),
                        key=lambda w:(w['top'],w['x0']))
            lines=[]
            for w in body:
                if not lines or w['top']-lines[-1][0]>1.5:
                    lines.append((w['top'],[]))
                lines[-1][1].append(w)
            for _,line in lines:
                if re.fullmatch(r'Page\s*\d+\s*of\s*\d+', ' '.join(w['text'] for w in sorted(line,key=lambda w:w['x0']))):
                    continue
                cells=[[] for _ in starts]
                for w in sorted(line,key=lambda w:w['x0']):
                    col=sum(w['x0']>=x-2 for x in starts)-1
                    if col>=0:
                        cells[col].append(w['text'])
                dt,_,pair,team_name,player,status,reason=[' '.join(c) for c in cells]
                if dt:
                    day=datetime.strptime(dt,'%m/%d/%Y').date().isoformat()
                if pair:
                    away,home=pair.replace(' ','').split('@')
                    match=(day,team_code(away),team_code(home))
                    team=None
                    if None in match:
                        raise ValueError(f'Unknown matchup {match}')
                if team_name:
                    name=team_name.replace(' ','').lower()
                    # "Hornets" also ends in "Nets". Match the complete nickname first.
                    suffix=max((s for s in TEAM_SUFFIXES if name.endswith(s)),key=len,default='')
                    team=TEAM_SUFFIXES.get(suffix)
                    if team is None or match is None or team not in match[1:]:
                        raise ValueError(f'Team mismatch {match}/{team_name}')
                if 'NOTYETSUBMITTED' in (reason+player+status).replace(' ','').upper():
                    status='NOT_YET_SUBMITTED'
                    player=''
                elif not status and not player:
                    continue
                elif status not in STATUSES or not player:
                    raise ValueError(f'Unsupported status or player on {path.name} p{number}: {player}/{status}')
                if match is None or team not in match[1:]:
                    raise ValueError('Player row without matchup and team')
                game=schedule.get(match)
                observations.append(dict(published_at=published.isoformat(),fetched_at=entry['fetched_at'],
                    date=day,away=match[1],home=match[2],team=team,player=player or None,status=status,
                    game_id=game['game_id'] if game else None,tipoff=game['start_utc'] if game else None,
                    pregame_eligible=bool(game and decision_eligible(published,parse_time(game['start_utc']))),
                    page=number,source_sha256=entry['sha256']))
    if not observations:
        raise ValueError(f'No statuses found in {path.name}')
    return observations


def run(root, schedule_file, out):
    entries=json.loads((root/'manifest.json').read_bytes())['entries']
    games=json.loads(schedule_file.read_bytes())['games']
    schedule={}
    for g in games:
        if g['status']=='final' and '2025-11-01'<=g['date']<='2025-12-05':
            key=(g['date'],g['away'],g['home'])
            if key in schedule:
                raise ValueError(f'Ambiguous schedule {key}')
            schedule[key]=g
    observations=[]
    for entry in entries:
        if entry['status']==200:
            observations.extend(parse_report(root/entry['file'],entry,schedule))
    team_snapshots=defaultdict(list)
    for r in observations:
        if r['pregame_eligible']:
            team_snapshots[r['game_id'],r['team'],r['published_at']].append(r)
    latest={}
    for (gid,team,ts),rs in sorted(team_snapshots.items()):
        players=[r['player'] for r in rs if r['player']]
        if len(set(players))!=len(players) or ('NOT_YET_SUBMITTED' in {r['status'] for r in rs} and players):
            raise ValueError(f'Conflicting status {gid}/{team}/{ts}')
        latest[gid,team]=dict(game_id=gid,team=team,published_at=ts,tipoff=rs[0]['tipoff'],
                              counts=dict(Counter(r['status'] for r in rs)))
    complete=Counter(r['game_id'] for r in latest.values() if 'NOT_YET_SUBMITTED' not in r['counts'])
    record(out/'observations.json',observations)
    record(out/'latest_pregame.json',list(latest.values()))
    record(out/'coverage.json',dict(reports=sum(e['status']==200 for e in entries),attempted=len(entries),
           player_status_rows=sum(r['player'] is not None for r in observations),
           no_submission_rows=sum(r['player'] is None for r in observations),
           unlinked_rows=sum(r['game_id'] is None for r in observations),
           linked_after_cutoff_rows=sum(bool(r['game_id']) and not r['pregame_eligible'] for r in observations),
           eligible_rows=sum(r['pregame_eligible'] for r in observations),
           eligible_games=len({r['game_id'] for r in latest.values()}),
           games_both_teams_submitted=sum(n==2 for n in complete.values()),
           report_manifest_sha256=digest((root/'manifest.json').read_bytes()),
           schedule_sha256=digest(schedule_file.read_bytes()),parser_sha256=digest(Path(__file__).read_bytes())))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('archive','schedule','out'):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    try:
        run(a.archive,a.schedule,a.out)
    except Exception as exc:
        record(a.out/'failure.json',dict(error=str(exc),type=type(exc).__name__))
        raise
