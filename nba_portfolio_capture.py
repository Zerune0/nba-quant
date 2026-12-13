"""Collect timestamped public books and actual live break signals for portfolio replay."""
import argparse
import fcntl
import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.error import URLError
from urllib.parse import quote

from nba_event_execution import contract, observation
from nba_games import ET, parse_time
from nba_identity import team_code
from sdv_data import read_public
from study_sources import digest, record, save

GAMMA='https://gamma-api.polymarket.com/events/slug/'
MARKET='https://gamma-api.polymarket.com/markets/'
BOOK='https://clob.polymarket.com/book?token_id='


def now():
    return datetime.now(timezone.utc)


def load(path):
    return json.loads(path.read_bytes())


def identity(raw,issue):
    event=json.loads(raw)
    market,=[m for m in event['markets'] if m['slug']==event['slug'] and m['sportsMarketType']=='moneyline']
    sides=list(map(team_code,json.loads(market['outcomes'])))
    tokens=json.loads(market['clobTokenIds'])
    if (len(set(tokens))!=2 or set(sides)!={issue['home'],issue['away']}
            or parse_time(market['gameStartTime'])!=parse_time(issue['start_utc'])
            or 'overtime' not in market['description'].casefold()):
        raise ValueError('Market identity or payout terms mismatch')
    return market,{k:tokens[sides.index(issue[k])] for k in ('home','away')}


def get_market(slug):
    return read_public(GAMMA+quote(slug,safe=''),limit=8_000_000)


def prepare(sports, folder, spec_path, slug):
    issue=load(sports/'pregame.json')
    spec=load(spec_path)
    if issue['date'] not in spec['batch_dates_et'] or now()>=parse_time(issue['start_utc']):
        raise ValueError('Portfolio game must be registered before scheduled tip')
    if not (sports/'advanced-enrollment.json').is_file():
        raise ValueError('The planned sports cohort lacks a pregame enrollment')
    raw=get_market(slug)
    observed=now()
    market,tokens=identity(raw,issue)
    schedule=market.get('feeSchedule') or {}
    if market.get('feesEnabled') is False:
        rate='0'
    elif schedule.get('exponent')==1 and 'rate' in schedule:
        rate=str(schedule['rate'])
    else:
        raise ValueError('Missing or unsupported fee schedule')
    if observed>=parse_time(issue['start_utc']) or market.get('closed'):
        raise ValueError('Market was not registered live before tip')
    folder.mkdir(parents=True,exist_ok=False)
    save(folder/'market-registration.json',raw)
    record(folder/'registration.json',dict(game_id=issue['game_id'],date=issue['date'],tip=issue['start_utc'],
        registered_at=observed.isoformat(),protocol_sha256=digest(spec_path.read_bytes()),market=market['conditionId'],
        market_sha256=digest(raw),slug=slug,tokens=tokens,fee_rate=rate,gamma_id=str(market['id']),
        pregame_sha256=digest((sports/'pregame.json').read_bytes())))


def capture(sports, folder, spec_path, interval):
    registration=load(folder/'registration.json')
    spec=load(spec_path)
    issue=load(sports/'pregame.json')
    if (digest(spec_path.read_bytes())!=registration['protocol_sha256']
            or registration['pregame_sha256']!=digest((sports/'pregame.json').read_bytes())):
        raise ValueError('Capture context has changed')
    deadline=parse_time(registration['tip'])+timedelta(hours=5)
    with (folder/'collector.guard').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        recognized={int(p.stem) for p in (folder/'signals').glob('*.json')}
        seen_paths=set()
        stamp=now().strftime('%Y%m%dT%H%M%S%fZ')
        record(folder/'runs'/f'{stamp}.json',dict(at=now().isoformat()))
        while now()<deadline:
            tick=now()
            for path in sorted((sports/'polls').glob('*/observation.json')):
                if path in seen_paths:
                    continue
                seen_paths.add(path)
                data=load(path)
                if 'final_score' in data:
                    return
                q=data.get('period')
                if (q in spec['eligible_periods'] and q not in recognized and data['prospective']
                        and data.get('layers',{}).get('next_period')==q+1
                        and timedelta(0)<=tick-parse_time(data['received_at'])<=timedelta(seconds=interval*3)):
                    verified=observation(path.parent,registration['game_id'],'selected')
                    record(folder/'signals'/f'{q}.json',dict(kind='checkpoint',id=f"{registration['game_id']}:{q}",
                        game_id=registration['game_id'],at=now().isoformat(),period=q,
                        p_home=verified['p_home'],source=verified))
                    recognized.add(q)
            tick_name=tick.strftime('%Y%m%dT%H%M%S%fZ')
            try:
                raw_status=read_public(MARKET+quote(registration['gamma_id'],safe=''),limit=1_000_000)
                market=json.loads(raw_status)
                tokens=registration['tokens']
                schedule=market.get('feeSchedule') or {}
                current_rate='0' if market.get('feesEnabled') is False else str(schedule['rate'])
                if (set(json.loads(market['clobTokenIds']))!=set(tokens.values())
                        or market['conditionId']!=registration['market']
                        or current_rate!=registration['fee_rate']):
                    raise ValueError('Live market metadata differs from registration')
                market_at=now()
                save(folder/'market-status'/f'{tick_name}.json',raw_status)
                for token in tokens.values():
                    stamp=now()
                    raw=read_public(BOOK+token,limit=1_000_000)
                    observed=now()
                    received=observed.strftime('%Y%m%dT%H%M%S%fZ')
                    book=json.loads(raw)
                    if book['asset_id']!=token or book['market']!=registration['market']:
                        raise ValueError('Wrong public order book')
                    published=datetime.fromtimestamp(int(book['timestamp'])/1000,timezone.utc)
                    if published>observed:
                        raise ValueError('Order book clock is ahead of capture')
                    save(folder/'books'/f'{received}.raw',raw)
                    record(folder/'books'/f'{received}.json',dict(kind='book',id=f'{token}:{received}',
                        game_id=issue['game_id'],token=token,at=observed.isoformat(),source_at=published.isoformat(),
                        requested_at=stamp.isoformat(),quote_sha256=digest(raw),status_observed_at=market_at.isoformat(),
                        status_file=f'{tick_name}.json',status_sha256=digest(raw_status),
                        open=market.get('acceptingOrders') is True and not market.get('closed')
                            and observed-market_at<=timedelta(seconds=spec['book_max_age_seconds'])))
            except (OSError,ValueError,KeyError,TypeError,URLError) as exc:
                record(folder/'failures'/f'{tick_name}.json',dict(at=now().isoformat(),reason=str(exc)))
            time.sleep(max(0,interval-(now()-tick).total_seconds()))


def assemble(spec_path, destination, entries, gaps):
    spec=load(spec_path)
    contracts={}
    rows=[]
    planned=[]
    for sports,folder in entries:
        reg=load(folder/'registration.json')
        gid=reg['game_id']
        planned.append(gid)
        if (reg['protocol_sha256']!=digest(spec_path.read_bytes())
                or digest((folder/'market-registration.json').read_bytes())!=reg['market_sha256']
                or parse_time(reg['registered_at'])>=parse_time(reg['tip'])
                or reg['date'] not in spec['batch_dates_et']):
            raise ValueError('Invalid pregame market registration')
        contracts[gid]=dict(tokens=reg['tokens'],fee_rate=reg['fee_rate'],market=reg['market'])
        for path in sorted((folder/'books').glob('*.json')):
            row=load(path)
            raw=path.with_suffix('.raw').read_bytes()
            if digest(raw)!=row['quote_sha256']:
                raise ValueError('Public book hash mismatch')
            book=json.loads(raw)
            if book['asset_id']!=row['token'] or book['market']!=reg['market']:
                raise ValueError('Archived public book identity mismatch')
            metadata=(folder/'market-status'/row['status_file']).read_bytes()
            status=json.loads(metadata)
            if (digest(metadata)!=row['status_sha256'] or status['conditionId']!=reg['market']
                    or row['open']!=(status.get('acceptingOrders') is True and not status.get('closed')
                    and timedelta(0)<=parse_time(row['at'])-parse_time(row['status_observed_at'])
                    <=timedelta(seconds=spec['book_max_age_seconds']))):
                raise ValueError('Archived market status mismatch')
            for side in ('bids','asks'):
                row[side]=[[level['price'],level['size']] for level in book[side]]
            row['book_revision']=book.get('hash') or digest(json.dumps(
                [row['source_at'],row['bids'],row['asks']],sort_keys=True).encode())
            rows.append(row)
        signals=sorted((folder/'signals').glob('*.json'))
        for path in signals:
            s=load(path)
            receipt_at=parse_time(s['source']['at'])
            snapshot=sports/'polls'/receipt_at.strftime('%Y%m%dT%H%M%S%fZ')
            if (s['source']!=observation(snapshot,gid,'selected') or s['p_home']!=s['source']['p_home']
                    or parse_time(s['at'])<receipt_at or s['period']!=s['source']['period']
                    or s['source']['seconds']!=0 or s['game_id']!=gid):
                raise ValueError('Forecast observation does not verify')
            rows.append(s)
        result_folder=folder/'final-market'
        if (result_folder/'receipt.json').exists():
            final=load(result_folder/'receipt.json')
            if digest((result_folder/'market.json').read_bytes())!=final['market_sha256']:
                raise ValueError('Final market hash mismatch')
            if signals:
                source=load(signals[-1])['source']
                final_receipt=sports/'independent-final/receipt.json'
                checked=contract(result_folder,final_receipt,source,gid)
                if checked['id']!=reg['market'] or checked['tokens']!=reg['tokens']:
                    raise ValueError('Settled contract identity changed')
                # Use when final was actually obtained, never backdate buying power.
                at=max(parse_time(final['at']),parse_time(load(final_receipt)['received_at']),parse_time(checked['closed']))
                rows.append(dict(kind='settlement',id=f'{gid}:settlement',game_id=gid,at=at.isoformat(),
                                 payout=checked['payout'],source=checked))
    if len(planned)!=len(set(planned)) or set(planned)&set(gaps):
        raise ValueError('Duplicate planned game')
    record(destination,dict(mode='prospective_public_dry_run',protocol_sha256=digest(spec_path.read_bytes()),
        evaluated_through=now().isoformat(),planned_games=sorted(planned+gaps),contracts=contracts,events=rows,
        data_gaps=gaps))


def settle_market(folder):
    reg=load(folder/'registration.json')
    result=folder/'final-market'
    raw=get_market(reg['slug'])
    observed=now()
    event=json.loads(raw)
    market,=[m for m in event['markets'] if m['conditionId']==reg['market']]
    if not market['closed']:
        raise ValueError('Market has not resolved')
    save(result/'market.json',raw)
    record(result/'receipt.json',dict(at=observed.isoformat(),market_sha256=digest(raw)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='mode',required=True)
    for action,fields in [('prepare',('sports','folder','protocol')),('capture',('sports','folder','protocol')),
                          ('settle-market',('folder',)),('assemble',('protocol','out'))]:
        cmd=sub.add_parser(action)
        for name in fields:
            cmd.add_argument(name,type=Path)
        if action=='prepare':
            cmd.add_argument('slug')
        elif action=='capture':
            cmd.add_argument('--interval',type=int,default=5)
        elif action=='assemble':
            cmd.add_argument('--pair',action='append',nargs=2,type=Path,default=[],metavar=('SPORTS','MARKET'))
            cmd.add_argument('--gap',action='append',default=[])
    a=p.parse_args()
    if a.mode=='prepare':
        prepare(a.sports,a.folder,a.protocol,a.slug)
    elif a.mode=='capture':
        if a.interval<5:
            p.error('Minimum poll interval is 5 seconds')
        capture(a.sports,a.folder,a.protocol,a.interval)
    elif a.mode=='settle-market':
        settle_market(a.folder)
    else:
        assemble(a.protocol,a.out,a.pair,a.gap)
