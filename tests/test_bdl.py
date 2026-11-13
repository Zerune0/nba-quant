import io
import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch
from bdl_data import BDLClient, collect
from nba_games import normalize_bdl, match_market, validate_games


def raw_game(identifier=1, state='final', season=2025):
    return dict(id=identifier, date='2026-01-05', season=season, status='Final', status_state=state,
                period=4, home_team_score=110, visitor_team_score=100, datetime='2026-01-06T00:00:00Z',
                home_team={'abbreviation': 'TOR'}, visitor_team={'abbreviation': 'PHI'})


class GamesTests(unittest.TestCase):
    def test_normalizes_season_and_status(self):
        g = normalize_bdl(raw_game())
        self.assertEqual(g['season'], 2026)
        self.assertEqual(g['home'], 'TOR')
        self.assertIsNone(g['neutral'])

    def test_lifecycle_precedence_and_postponed(self):
        r = raw_game(state='canceled')
        self.assertEqual(normalize_bdl(r)['status'], 'canceled')
        self.assertIsNone(normalize_bdl(r)['home_score'])
        r['postponed'] = True
        self.assertEqual(normalize_bdl(r)['status'], 'postponed')

    def test_invalid_final_score(self):
        r = raw_game()
        r['home_team_score'] = r['visitor_team_score']
        with self.assertRaises(ValueError): normalize_bdl(r)

    def test_match_does_not_assume_outcome_order(self):
        g = normalize_bdl(raw_game(state='scheduled'))
        row = dict(outcome_0_team='PHI', outcome_1_team='TOR', game_start_utc=g['start_utc'])
        self.assertEqual(match_market(row, [g])[1], 'MATCHED')
        self.assertEqual(match_market(row, [g, dict(g, game_id='2')])[1], 'AMBIGUOUS_SCHEDULE')
        g['status'] = 'final'
        self.assertEqual(match_market(row, [g])[1], 'GAME_NOT_SCHEDULED')

    def test_match_rejects_changed_time(self):
        g = normalize_bdl(raw_game(state='scheduled'))
        row = dict(outcome_0_team='PHI', outcome_1_team='TOR', game_start_utc='2026-01-07T00:00:00Z')
        self.assertEqual(match_market(row, [g])[1], 'NO_SCHEDULE_MATCH')

    def test_cached_final_score_is_revalidated(self):
        for value in (True,110.5,float('nan'),-1,None):
            with self.subTest(value=value):
                g=normalize_bdl(raw_game());g['home_score']=value
                with self.assertRaises(ValueError):validate_games([g])

    def test_cached_season_and_neutral_types_are_not_coerced(self):
        for extra in ({'season':True},{'season':'2026'},{'neutral':'false'}):
            g=normalize_bdl(raw_game());g.update(extra)
            with self.assertRaises(ValueError):validate_games([g])

    def test_cached_calendar_and_timezone_must_be_valid(self):
        for extra in ({'date':'2026-02-30'},{'start_utc':'2026-01-05T19:00:00'}):
            g=normalize_bdl(raw_game());g.update(extra)
            with self.assertRaises(ValueError):validate_games([g])

    def test_non_list_cache_rejected(self):
        with self.assertRaises(ValueError):validate_games({'games':[]})


class BDLClientTests(unittest.TestCase):
    def test_key_must_be_for_bdl(self):
        for k in ('', 'pm_test', 'token\r\nheader'):
            with self.assertRaises(ValueError): BDLClient(k)

    def test_auth_header_and_fixed_route(self):
        client = BDLClient('FAKE_TEST_KEY')
        captured = []
        class Opener:
            def open(self, req, timeout):
                captured.append(req)
                return io.BytesIO(b'{"data": [], "meta": {}}')
        client._opener = Opener()
        self.assertEqual(client.games_page(2025, '2026-01-05')['data'], [])
        req = captured[0]
        self.assertEqual(req.get_method(), 'GET')
        self.assertEqual(req.get_header('Authorization'), 'FAKE_TEST_KEY')
        self.assertTrue(req.full_url.startswith('https://api.balldontlie.io/v1/games?'))
        self.assertNotIn('FAKE_TEST_KEY', req.full_url)

    def test_pagination_and_local_checkpoint(self):
        class Fake:
            def __init__(self): self.calls = []
            def games_page(self, season, end_date, cursor=None):
                self.calls.append(cursor)
                return {'data': [raw_game(1 if cursor is None else 2)],
                        'meta': {'next_cursor': 2 if cursor is None else None}}
        client = Fake()
        with tempfile.TemporaryDirectory() as d:
            dataset = collect(client, 2025, 2025, '2026-01-06', Path(d))
            self.assertEqual(len(dataset['games']), 2)
            self.assertTrue(dataset['pagination_complete'])
            self.assertNotIn('Authorization', (Path(d) / 'games.json').read_text())
        self.assertEqual(client.calls, [None, 2])

    def test_repeating_cursor_rejected(self):
        class Fake:
            def games_page(self, season, end_date, cursor=None):
                return {'data': [raw_game(1 if cursor is None else 2)], 'meta': {'next_cursor': 2}}
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(RuntimeError): collect(Fake(), 2025, 2025, '2026-01-06', Path(d))
            self.assertFalse((Path(d) / 'games.json').exists())


if __name__ == '__main__': unittest.main()
