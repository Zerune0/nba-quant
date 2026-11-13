"""Synthetic integration fixtures; not real NBA predictions or performance evidence."""
import json
import hashlib
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from run_nba import run


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.now = datetime(2026, 11, 12, 16, tzinfo=timezone.utc)
        self.games = [dict(game_id=f'h{i}', source='balldontlie', date='2026-11-10', season=2027,
                           home='TOR', away='PHI', start_utc='2026-11-10T00:00:00Z', status='final',
                           home_score=110, away_score=100, neutral=False,
                           fetched_at_utc='2026-11-12T15:59:00Z') for i in range(20)]
        self.games += [dict(game_id='future', source='balldontlie', date='2026-11-12', season=2027,
                            home='TOR', away='PHI', start_utc='2026-11-13T00:00:00Z', status='scheduled',
                            neutral=None, fetched_at_utc='2026-11-12T15:59:00Z')]
        self.row = dict(market_id='123', event_slug='nba-tor-phi-2026-11-12', game='Synthetic TOR vs PHI',
                        outcome_0_team='TOR', outcome_1_team='PHI', identity_status='PASS', quote_status='PASS',
                        game_start_utc='2026-11-13T00:00:00Z', outcome_0_ask='.26', live=False)

    def test_full_pass_is_read_only_and_quotes_follow_forecast(self):
        clock_values = iter([self.now, self.now + timedelta(seconds=1), self.now + timedelta(seconds=3)])
        calls = []
        def fake_fetch(output):
            calls.append(output)
            row = dict(self.row, fetched_at_utc=(self.now + timedelta(seconds=len(calls))).isoformat())
            return {'rows': [row]}
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            dataset = root / 'games.json'
            dataset.write_text(json.dumps(dict(source='balldontlie', pagination_complete=True,
                                               completed_at_utc='2026-11-12T15:59:00Z', games=self.games)))
            directory, report = run(dataset, root / 'runs', fetch=fake_fetch, clock=lambda: next(clock_values))
            self.assertEqual(report['forecast_count'], 1)
            self.assertEqual(report['orders_submitted'], 0)
            self.assertFalse(report['execution_allowed'])
            self.assertEqual(report['results'][0]['comparison'], 'MODEL_ABOVE_ASK')
            self.assertFalse(report['results'][0]['execution_allowed'])
            self.assertTrue((directory / 'report.md').exists())
            self.assertEqual(len(calls), 2)

    def test_missing_source_stops_before_network(self):
        with tempfile.TemporaryDirectory() as d:
            def forbidden_fetch(_): self.fail('Should not access network without independent data')
            with self.assertRaises(ValueError):
                run(Path(d) / 'missing.json', Path(d) / 'runs', fetch=forbidden_fetch)

    def test_input_digest_is_for_consumed_bytes_even_if_file_changes(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);dataset=root/'games.json'
            original=json.dumps(dict(source='balldontlie',pagination_complete=True,
                                     completed_at_utc='2026-11-12T15:59:00Z',games=self.games)).encode()
            dataset.write_bytes(original);calls=[]
            def changing_fetch(output):
                calls.append(output)
                dataset.write_text('{}')
                return {'rows':[dict(self.row,fetched_at_utc=self.now.isoformat())]}
            _,report=run(dataset,root/'runs',fetch=changing_fetch,clock=lambda:self.now)
            self.assertEqual(report['independent_data_sha256'],hashlib.sha256(original).hexdigest())
            self.assertNotEqual(report['independent_data_sha256'],hashlib.sha256(dataset.read_bytes()).hexdigest())


if __name__ == '__main__': unittest.main()
