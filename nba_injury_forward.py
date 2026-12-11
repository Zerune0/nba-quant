"""Freeze injury-adjusted probabilities alongside issued pregame forecasts."""
import argparse
import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlparse

from nba_games import parse_time
from nba_injury_index import parse_report
from nba_result_snapshot import finals
from sdv_data import read_public
from study_sources import digest, record, save
from nba_walkforward_verify import scores

BASE='https://ak-static.cms.nba.com/referee/injury/'
MODEL=Path(__file__).resolve().parent/'experiments/pregame-injury-expansion'


def load(p):
    return json.loads(p.read_bytes())


def acquire(url, directory):
    name=Path(urlparse(url).path).name
    match=re.fullmatch(r'Injury-Report_(\d{4}-\d\d-\d\d)_\d{2}(?:_\d{2})?[AP]M\.pdf',name)
    if not match or url!=BASE+name:
        raise ValueError('Expected a public official NBA PDF URL')
    raw=read_public(url,limit=3_000_000)
    stamp=datetime.now(timezone.utc).isoformat()
    if not raw.startswith(b'%PDF-'):
        raise ValueError('Invalid NBA report format')
    save(directory/name,raw)
    record(directory/'receipt.json',dict(url=url,day=match[1],file=name,sha256=digest(raw),fetched_at=stamp))


def index(directory,schedule,out):
    meta=load(directory/'receipt.json')
    g=load(schedule)['games']
    index={(r['date'],r['away'],r['home']):r for r in g if r['date']>=meta['day']}
    rows=parse_report(directory/meta['file'],meta,index)
    record(out,dict(rows=rows,pdf_sha256=meta['sha256'],received_at=meta['fetched_at'],
        schedule_sha256=digest(schedule.read_bytes())))


def issue(index_file,current,baseline,out,*, now=None):
    from scipy.special import expit,logit
    from nba_injury_expansion import exposure, latest_reports, prior_minutes, team_boxes
    now=now or datetime.now(timezone.utc)
    original=load(baseline)
    gid=original['game_id']
    doc=load(index_file)
    start=parse_time(original['start_utc'])
    cutoff=start-timedelta(hours=1)
    if now>cutoff or parse_time(doc['received_at'])>now or parse_time(original['issued_at'])>now:
        raise ValueError('Injury prediction is outside the freeze window')
    files=['schedule/games.json','players/manifest.json']
    for key in files:
        if digest((current/key).read_bytes())!=original['sources'][key]:
            raise ValueError('Different schedule or player archive from original prediction')
    if doc['schedule_sha256']!=original['sources'][files[0]]:
        raise ValueError('Injury index used a different schedule')
    schedule=load(current/files[0])
    manifest=load(current/files[1])
    if any(parse_time(t)>parse_time(original['issued_at']) for t in
           [schedule['completed_at_utc'],manifest['fetched_at'],*(a['updated_at'] for a in manifest['files'])]):
        raise ValueError('Post-issuance schedule or statistics')
    game,=[g for g in schedule['games'] if g['game_id']==gid]
    if game['status']!='scheduled' or any(game[k]!=original[k] for k in ('home','away','date','start_utc')):
        raise ValueError('Game is not the original scheduled fixture')
    eligible=[r for r in doc['rows'] if r['game_id']==gid and parse_time(r['published_at'])<=parse_time(doc['received_at'])]
    stamp,teams=latest_reports(eligible,{gid:game})[gid]
    model=load(MODEL/'lock.json')
    if model['selected']!='minutes_5':
        raise ValueError('Unexpected model window')
    weights=load(MODEL/'protocol.json')['availability_weights']
    boxes,sha=team_boxes(current,game['season'])
    side_results={}
    for team in (game['home'],game['away']):
        report=teams.get(team)
        if not report or 'NOT_YET_SUBMITTED' in report.values():
            raise ValueError(f'Missing report for {team}')
        past=sorted((g for g in schedule['games'] if g['status']=='final' and g['date']<=original['history_through']
                    and team in (g['home'],g['away'])),key=lambda g:(g['date'],g['game_id']))[-5:]
        rotation=prior_minutes([(g['game_id'],boxes.get((g['game_id'],team))) for g in past]) if len(past)==5 else None
        if rotation is None:
            raise ValueError(f'Insufficient verified minutes for {team}')
        _,lost,matched,unmatched=exposure(report,rotation,weights)
        side_results[team]=dict(estimated_lost_minutes=lost,matched=matched,unmatched=unmatched,
                                 prior_game_ids=[g['game_id'] for g in past])
    h,a=(side_results[game[k]]['estimated_lost_minutes'] for k in ('home','away'))
    b,s=model['coefficients']['minutes_5']
    old=original['logistic']
    p=float(expit(logit(old)+b+s*(h-a)/24))
    record(out,dict(game_id=gid,home=game['home'],away=game['away'],start_utc=start.isoformat(),
        issued_at=now.isoformat(),published_at=stamp.isoformat(),received_at=doc['received_at'],
        old=old,injury_minutes=p,teams=side_results,history_through=original['history_through'],
        baseline_sha256=digest(baseline.read_bytes()),pdf_sha256=doc['pdf_sha256'],index_sha256=digest(index_file.read_bytes()),
        player_box_sha256=sha,model_sha256=digest((MODEL/'lock.json').read_bytes())))


def settle(issued, receipt, out):
    row=load(issued)
    board=finals(receipt)
    result,=[g for g in board['games'] if g['game_id']==row['game_id']]
    start=parse_time(result['start_utc'])
    if (any(result[k]!=row[k] for k in ('home','away')) or parse_time(row['start_utc'])!=start
            or not parse_time(row['published_at'])<=parse_time(row['received_at'])<=parse_time(row['issued_at'])
                   <=start-timedelta(hours=1) or parse_time(board['completed_at_utc'])<=start):
        raise ValueError('Invalid result identity or observation chronology')
    y=int(result['home_score']>result['away_score'])
    record(out,dict(game_id=row['game_id'],issued_sha256=digest(issued.read_bytes()),
        receipt_sha256=digest(receipt.read_bytes()),final_score=[result['home_score'],result['away_score']],
        scores={k:scores([dict(row,result=y)],k) for k in ('old','injury_minutes')}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='mode',required=True)
    a=sub.add_parser('acquire')
    a.add_argument('url')
    a.add_argument('directory',type=Path)
    for mode,keys in [('index',('directory','schedule','out')),('issue',('index_file','current','baseline','out')),
                      ('settle',('issued','receipt','out'))]:
        q=sub.add_parser(mode)
        for k in keys:
            q.add_argument(k,type=Path)
    args=vars(p.parse_args())
    mode=args.pop('mode')
    dict(acquire=acquire,index=index,issue=issue,settle=settle)[mode](**args)
