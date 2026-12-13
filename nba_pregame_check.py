"""Perform one read-only fixture, contract, and book check and save a pregame receipt."""
import argparse
import json
import math
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote

from nba_games import ET, parse_time
from nba_identity import team_code
from nba_portfolio_capture import BOOK, GAMMA, identity
from nba_portfolio_forward import levels
from nba_readonly import BASE
from nba_result_snapshot import url
from sdv_data import read_public
from study_sources import digest, record, save

ROOT = Path(__file__).resolve().parent
PROTOCOL = ROOT/'experiments/portfolio-forward/protocol.json'


def verified_fixture(board, day, gid, at):
    if not any(league.get('slug')=='nba' for league in board['leagues']) or len(board['events'])>=100:
        raise ValueError('ESPN scoreboard scope could not be verified')
    event,=[e for e in board['events'] if str(e['id'])==gid]
    competition,=event['competitions']
    start=parse_time(event['date'])
    if (parse_time(competition['date'])!=start or start.astimezone(ET).date()!=day
            or start<=at or competition['status']['type']['state']!='pre'):
        raise ValueError('The ESPN fixture is not a verified upcoming game')
    teams={c['homeAway']:team_code(c['team']['abbreviation']) for c in competition['competitors']}
    if set(teams)!={'home','away'} or teams['home']==teams['away']:
        raise ValueError('Invalid home/away mapping')
    return dict(game_id=gid,date=day.isoformat(),start_utc=start.isoformat(),**teams)


def verified_book(doc, condition, token, received, max_age):
    if doc['market']!=condition or doc['asset_id']!=token:
        raise ValueError('Book has a different contract or outcome token')
    stamped=datetime.fromtimestamp(int(doc['timestamp'])/1000,timezone.utc)
    if not timedelta(0)<=received-stamped<=timedelta(seconds=max_age):
        raise ValueError(f'Book outside frozen freshness window ({(received-stamped).total_seconds():.3f} s)')
    bids=levels([[r['price'],r['size']] for r in doc['bids']],True)
    asks=levels([[r['price'],r['size']] for r in doc['asks']],False)
    if not bids or not asks or bids[0][0]>=asks[0][0]:
        raise ValueError('Missing or crossed bid/ask depth')
    return dict(source_at=stamped.isoformat(),age_seconds=(received-stamped).total_seconds(),
                bid_levels=len(bids),ask_levels=len(asks),best_bid=str(bids[0][0]),best_ask=str(asks[0][0]))


def verified_enrollment(sports, fixture, at):
    raw=(sports/'pregame.json').read_bytes()
    forecast=json.loads(raw)
    context=(sports/'three-layer-context.json').read_bytes()
    enrolled=json.loads((sports/'advanced-enrollment.json').read_bytes())
    if (any(forecast[k]!=fixture[k] for k in ('game_id','date','home','away'))
            or parse_time(forecast['start_utc'])!=parse_time(fixture['start_utc'])
            or enrolled['game_id']!=fixture['game_id'] or enrolled['pregame_sha256']!=digest(raw)
            or enrolled['context_sha256']!=digest(context)
            or not parse_time(forecast['issued_at'])<=parse_time(enrolled['enrolled_at'])<=at
            or at>=parse_time(fixture['start_utc'])):
        raise ValueError('Frozen forecast or enrollment does not match the fixture')
    return dict(enrolled_at=enrolled['enrolled_at'],lock_sha256=enrolled['lock_sha256'])


def check(day,gid,slug,out,sports=None,polymates=False,reader=read_public):
    spec=json.loads(PROTOCOL.read_bytes())
    out.mkdir(parents=True,exist_ok=False)
    checks={}
    def stamp():
        return datetime.now(timezone.utc)
    def attempt(name,source=None,limit=2_000_000,validate=None):
        started=stamp()
        rec=dict(requested_at=started.isoformat())
        if source:
            rec['url']=source
        try:
            raw=None
            if source:
                raw=reader(source,limit=limit)
                rec['received_at']=stamp().isoformat()
                rec['http_status']=200
                rec['sha256']=digest(raw)
                save(out/f'{name}.json',raw)
            result=validate(raw,stamp())
            rec.update(status='passed',details=result)
        except (OSError,ValueError,KeyError,TypeError,IndexError,URLError,OverflowError) as exc:
            rec.update(status='failed',error=str(exc))
            if isinstance(exc,HTTPError):
                rec['http_status']=exc.code
        checks[name]=rec
        return rec.get('details')
    def blocked(name,reason):
        checks[name]=dict(status='not_checked',error=reason)
    fixture=attempt('espn',url(day),8_000_000,lambda raw,at:verified_fixture(json.loads(raw),day,gid,at))
    matched={}
    def contract_check(raw,at):
        market,tokens=identity(raw,fixture)
        if market.get('acceptingOrders') is not True or market.get('closed') is not False:
            raise ValueError('Public market is not accepting orders')
        schedule=market.get('feeSchedule') or {}
        rate=0. if market.get('feesEnabled') is False else float(schedule['rate']) if schedule.get('exponent')==1 else None
        if rate is None or not math.isfinite(rate) or not 0<=rate<=1:
            raise ValueError('Missing or unsupported market fee schedule')
        matched.update(condition=market['conditionId'],tokens=tokens,fee_rate=rate)
        return matched
    if fixture:
        attempt('contract',GAMMA+quote(slug,safe=''),8_000_000,contract_check)
    else:
        blocked('contract','Verified ESPN fixture missing')
    for side in ('home','away'):
        name='book_'+side
        if matched:
            token=matched['tokens'][side]
            attempt(name,BOOK+quote(token,safe=''),validate=lambda raw,at:verified_book(
                json.loads(raw),matched['condition'],token,at,spec['book_max_age_seconds']))
        else:
            blocked(name,'Verified market contract missing')
    if sports and fixture:
        attempt('enrollment',validate=lambda _,at:verified_enrollment(sports,fixture,at))
    else:
        blocked('enrollment','Provide the matching manually frozen sports directory' if not sports else 'Verified ESPN fixture missing')
    if polymates:
        attempt('polymates_public_nba',BASE+'/api/events?tag=nba&limit=1&offset=0',
                validate=lambda raw,_:public_events(raw))
    core=('espn','contract','book_home','book_away')
    missing=[name for name,row in checks.items() if row['status']!='passed']
    result=dict(mode='manual_read_only_preflight',checked_at=stamp().isoformat(),date_et=day.isoformat(),
        game_id=gid,polymarket_slug=slug,protocol_sha256=digest(PROTOCOL.read_bytes()),
        on_frozen_batch_date=day.isoformat() in spec['batch_dates_et'],
        source_checks_passed=all(checks[k]['status']=='passed' for k in core),
        enrollment_verified=checks['enrollment']['status']=='passed',
        continuous_capture_verified=False,checks=checks,missing=missing,
        counts_for_forward=False,orders_submitted=0)
    record(out/'receipt.json',result)
    return result


def public_events(raw):
    doc=json.loads(raw)
    if 'error' in doc or not isinstance(doc.get('events'),list):
        raise ValueError('Unexpected Polymates public events response')
    return dict(events_returned=len(doc['events']),verifies_book=False)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('day',type=date.fromisoformat)
    p.add_argument('game_id')
    p.add_argument('polymarket_slug')
    p.add_argument('out',type=Path)
    p.add_argument('--sports',type=Path)
    p.add_argument('--probe-polymates',action='store_true')
    a=p.parse_args()
    result=check(a.day,a.game_id,a.polymarket_slug,a.out,a.sports,a.probe_polymates)
    print(json.dumps({key:result[key] for key in ('source_checks_passed','enrollment_verified','missing')}))
    raise SystemExit(0 if not result['missing'] else 2)
