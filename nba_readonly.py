#!/usr/bin/env python3
"""Public Polymates NBA snapshots. GET only; no credentials or trading methods."""
import argparse
import csv
import json
import re
import sys
import ssl
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlencode, quote
from urllib.request import Request, urlopen

from nba_identity import identity, quote_issues

# Some macOS Python installers omit their CA bundle; use the OS bundle, keeping TLS verification enabled.
TLS = ssl.create_default_context(cafile='/etc/ssl/cert.pem') if sys.platform == 'darwin' and Path('/etc/ssl/cert.pem').is_file() else ssl.create_default_context()
BASE = 'https://polymates-api-3px2gz5ida-ue.a.run.app'
GAME = re.compile(r'^nba-[a-z0-9]+-[a-z0-9]+-\d{4}-\d{2}-\d{2}$')


def get_json(path, params=None):
    # No authentication, cookies, user-controlled host, or write requests.
    url = BASE + path + ('?' + urlencode(params) if params else '')
    request = Request(url, headers={'Accept': 'application/json', 'User-Agent': 'NBAResearchReadOnly/0.1'}, method='GET')
    try:
        with urlopen(request, timeout=30, context=TLS) as response:
            result = json.load(response)
    except HTTPError as exc:
        raise RuntimeError(f'Public API returned HTTP {exc.code}; stop and retry later (do not bypass limits).') from None
    if isinstance(result, dict) and 'error' in result:
        raise RuntimeError('Public API returned an error; no authentication fallback attempted.')
    return result


def select_game(event):
    return bool(GAME.fullmatch(event.get('slug', ''))) and not event.get('closed', False) and not (event.get('game') or {}).get('ended', False)


def rows_for(event, fetched_at):
    rows = []
    game = event.get('game') or {}
    for market in event.get('markets', []):
        outcomes = market.get('outcomes') or []
        # Full-game moneyline only: exclude props, spreads, totals and period markets.
        if market.get('sportsMarketType') != 'moneyline' or len(outcomes) != 2 or market.get('question') != event.get('title'):
            continue
        if not market.get('active') or market.get('resolved') or market.get('settled') or market.get('enabled') is False:
            continue
        checks = identity(event, market)
        quote_problem = quote_issues(market)
        rows.append(dict(**checks, quote_status='REVIEW' if quote_problem else 'PASS',
            quote_issues=quote_problem, fetched_at_utc=fetched_at, source='polymates_public_catalog',
            event_slug=event['slug'], event_id=event['id'], game=event['title'],
            game_start_utc=game.get('startTime'), live=game.get('live'), period=game.get('period'),
            market_id=market['id'], outcome_0=outcomes[0], outcome_1=outcomes[1],
            outcome_0_price=market.get('price'), outcome_0_bid=market.get('bestBid'),
            outcome_0_ask=market.get('bestAsk'), last_trade=market.get('lastTrade'),
            tick=market.get('tick'), volume=market.get('volume'),
            quote_timestamp_utc='', price_kind='DISPLAY_ONLY', freshness_status='UNVERIFIED',
            depth_verified=False, model_probability='', signal='NOT_EVALUATED'))
    return rows


def collect_snapshot(output=Path('data')):
    observed = datetime.now(timezone.utc)
    events, offset = [], 0
    for _ in range(20):
        page = get_json('/api/events', {'tag': 'nba', 'limit': 100, 'offset': offset})
        if not isinstance(page, dict) or not isinstance(page.get('events'), list):
            raise RuntimeError('Unexpected event response schema')
        batch = page['events']
        events.extend(batch)
        offset += len(batch)
        if not batch and offset < page['total']:
            raise RuntimeError('Empty page before reported total; discovery may be incomplete')
        if offset >= page['total']:
            break
    else:
        raise RuntimeError('Pagination limit reached; refusing to export an incomplete discovery')
    snapshots, rows, seen = [], [], set()
    for event in events:
        if not select_game(event) or event['id'] in seen:
            continue
        seen.add(event['id'])
        # Request full detail: list views may filter inactive markets or compact descriptions.
        full = get_json('/api/events/' + quote(event['slug'], safe=''))
        if not isinstance(full, dict) or full.get('slug') != event['slug'] or not isinstance(full.get('markets'), list):
            raise RuntimeError('Unexpected event detail schema')
        fetched_at = datetime.now(timezone.utc).isoformat()
        if select_game(full):
            snapshots.append({'fetched_at_utc': fetched_at, 'event': full})
            rows.extend(rows_for(full, fetched_at))
    stamp = observed.strftime('%Y%m%dT%H%M%S%fZ')
    output.mkdir(parents=True, exist_ok=True)
    raw_path = output / f'nba_snapshot_{stamp}.json'
    raw_path.write_text(json.dumps({'base_url': BASE, 'run_started_at_utc': observed.isoformat(),
        'note': 'Fetch times are not exchange quote timestamps. Quotes are catalog snapshots, not verified executable depth. No model or orders.',
        'discovered_events': len(events), 'games': snapshots}, ensure_ascii=False, indent=2), encoding='utf-8')
    csv_path = output / f'nba_moneyline_{stamp}.csv'
    if rows:
        with csv_path.open('w', encoding='utf-8-sig', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(f'NBA events scanned: {len(events)}; active single games: {len(snapshots)}; full-game moneylines: {len(rows)}')
    for row in rows:
        print(f"{row['game']} | {row['game_start_utc']} | {row['outcome_0']}: bid={row['outcome_0_bid']}, ask={row['outcome_0_ask']} | market={row['market_id']} | identity={row['identity_status']}, quote={row['quote_status']}")
    print(f'Raw snapshot: {raw_path.resolve()}')
    if rows:
        print(f'Quotes CSV: {csv_path.resolve()}')
    return {'rows': rows, 'raw_path': raw_path, 'csv_path': csv_path if rows else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('data'))
    args = parser.parse_args()
    collect_snapshot(args.output)


if __name__ == '__main__':
    try:
        main()
    except (RuntimeError, OSError, ValueError, KeyError) as exc:
        print(f'Read-only collection stopped: {exc}', file=sys.stderr)
        sys.exit(1)
