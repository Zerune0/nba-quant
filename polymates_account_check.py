"""Interactive authenticated GET-only check. Never persists the API key."""
import argparse
import getpass
import json
import re
import sys
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import HTTPRedirectHandler, Request, build_opener, HTTPSHandler
from nba_readonly import BASE, TLS


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        # Never forward the bearer token to another URL.
        return None


def normalize_key(value):
    if not isinstance(value, str):
        raise ValueError('密钥输入无效；内容未记录。')
    key = value.strip()
    if not key:
        raise ValueError('没有收到密钥。请粘贴完整密钥，再按回车；输入不会显示。')
    if key.lower().startswith('bearer '):
        key = key[7:].strip()
    if len(key) >= 2 and key[0] == key[-1] and key[0] in (chr(34), chr(39)):
        key = key[1:-1].strip()
    if not re.fullmatch(r'pm_[A-Za-z0-9_-]+', key):
        raise ValueError('格式不符：请复制以 pm_ 开头的完整密钥，不是名称、编号或带省略号的前缀。内容未记录。')
    return key


class ReadOnlyClient:
    def __init__(self, key):
        self._key = normalize_key(key)
        self._opener = build_opener(NoRedirect(), HTTPSHandler(context=TLS))

    def _get(self, path):
        allowed = (path == '/api/me' or
                   re.fullmatch(r'/api/leagues/[A-Za-z0-9_-]+', path) or
                   re.fullmatch(r'/api/markets/[0-9]+/book\?league=[A-Za-z0-9_-]+', path))
        if not allowed:
            raise ValueError('Route is outside the read-only allowlist.')
        req = Request(BASE + path, headers={'Authorization': 'Bearer ' + self._key,
                                           'Accept': 'application/json'}, method='GET')
        try:
            with self._opener.open(req, timeout=20) as response:
                data = json.load(response)
        except HTTPError as exc:
            # Do not print request headers, response bodies or credentials.
            raise RuntimeError(f'API HTTP {exc.code}; no retry or write request attempted.') from None
        except (URLError, OSError, ValueError):
            raise RuntimeError('Network or JSON failure; request details are not logged.') from None
        if not isinstance(data, dict) or 'error' in data:
            raise RuntimeError('Unexpected API response; response body is not logged.')
        return data

    def check(self, league_id, market_id):
        if not re.fullmatch(r'[A-Za-z0-9_-]+', league_id) or not re.fullmatch(r'[0-9]+', market_id):
            raise ValueError('Invalid league or market ID.')
        me = self._get('/api/me')
        leagues = me.get('leagues')
        if not isinstance(leagues, list) or not any(l.get('id') == league_id for l in leagues):
            raise RuntimeError('Selected league was not returned in your memberships.')
        league = self._get('/api/leagues/' + league_id)
        # Only a confirmed mirror league is supported in this tool.
        if league.get('mode') != 'mirror':
            raise RuntimeError('Selected league is not confirmed as mirror; stopped before book lookup.')
        book = self._get('/api/markets/' + market_id + '/book?' + urlencode({'league': league_id}))
        if book.get('quotedIn') != 'yes' or book.get('source') != 'polymarket':
            raise RuntimeError('Unexpected order book source or outcome orientation.')
        bids, asks = book.get('bids'), book.get('asks')
        if not isinstance(bids, list) or not isinstance(asks, list):
            raise RuntimeError('Unexpected order book schema.')
        return {'authenticated': True, 'league_mode': 'mirror', 'market_id': market_id,
                'quoted_in': 'outcome_0 (yes)', 'bid_levels': len(bids), 'ask_levels': len(asks),
                'best_bid': bids[0] if bids else None, 'best_ask': asks[0] if asks else None,
                'upstream_freshness': 'UNVERIFIABLE', 'synthetic_fallback': 'UNVERIFIABLE',
                'execution_verified': False, 'orders_submitted': 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--league', required=True, help='Explicit league ID; no default league selection')
    parser.add_argument('--market', required=True, help='Market ID, not event ID or token ID')
    args = parser.parse_args()
    if not sys.stdin.isatty():
        raise RuntimeError('Run interactively in a terminal; API key input must be hidden.')
    for attempt in range(3):
        key = getpass.getpass('粘贴完整 API key 后按回车（隐藏输入，不保存）: ')
        try:
            client = ReadOnlyClient(key)
            break
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            if attempt == 2:
                raise RuntimeError('连续三次输入未通过本机格式检查；没有发送 API 请求。') from None
        finally:
            del key
    print(json.dumps(client.check(args.league, args.market), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    try:
        main()
    except (ValueError, RuntimeError) as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(1)
