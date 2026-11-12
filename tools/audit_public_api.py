"""Probe documented read-only routes without credentials. Never sends write requests."""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nba_readonly import BASE, TLS


def probe(path):
    request = Request(BASE + path, headers={'Accept': 'application/json'}, method='GET')
    try:
        with urlopen(request, context=TLS, timeout=20) as response:
            status, body = response.status, json.load(response)
    except HTTPError as error:
        status = error.code
        raw = error.read().decode()
        try:
            body = json.loads(raw)
        except ValueError:
            body = {'error': 'Empty or non-JSON error response'}
    summary = {'path': path, 'status': status, 'checked_at_utc': datetime.now(timezone.utc).isoformat()}
    if status != 200:
        summary['error'] = body.get('error') if isinstance(body, dict) else 'non-object error'
    elif isinstance(body, list):
        summary['items'] = len(body)
        if body:
            summary['first_item_keys'] = list(body[0]) if isinstance(body[0], dict) else []
    elif isinstance(body, dict):
        summary['keys'] = list(body)
        if 'events' in body:
            summary['total'] = body.get('total')
        if path.endswith('/status'):
            summary['body'] = body
    return summary, body


def main():
    checks = []
    first, page = probe('/api/events?tag=nba&limit=1')
    checks.append(first)
    if first['status'] != 200 or not page.get('events'):
        raise RuntimeError('NBA discovery failed; cannot choose a live market for audit')
    event = page['events'][0]
    detail, full = probe('/api/events/' + event['slug'])
    checks.append(detail)
    market_id = str(full['markets'][0]['id'])
    for path in [f'/api/markets/{market_id}', f'/api/markets/{market_id}/history?range=1h',
                 f'/api/markets/{market_id}/book', '/api/me', '/api/live/status', '/api/stream']:
        summary, _ = probe(path)
        checks.append(summary)
    result = {'base_url': BASE, 'credentials_sent': False, 'methods': ['GET'], 'checks': checks}
    out = Path('data')
    out.mkdir(exist_ok=True)
    target = out / ('api_audit_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '.json')
    target.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print('Saved:', target)


if __name__ == '__main__':
    main()
