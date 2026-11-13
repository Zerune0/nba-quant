import unittest
from datetime import datetime, timedelta, timezone
from nba_forecast import EloState, forecast


class ForecastTests(unittest.TestCase):
    def setUp(self):
        self.now = datetime(2026, 11, 12, 16, tzinfo=timezone.utc)
        self.games = [dict(game_id=str(i), source='balldontlie', date=f'2026-11-{i+1:02d}', season=2027,
                           home='TOR', away='PHI', start_utc=f'2026-11-{i+1:02d}T00:00:00Z', status='final',
                           home_score=110, away_score=100, neutral=False,
                           fetched_at_utc='2026-11-12T15:59:00Z') for i in range(10)]
        self.upcoming = dict(game_id='next', source='balldontlie', date='2026-11-12', season=2027,
                             home='TOR', away='PHI', start_utc='2026-11-13T00:00:00Z', status='scheduled',
                             neutral=None, fetched_at_utc='2026-11-12T15:59:00Z')
        self.dataset = dict(source='balldontlie', pagination_complete=True, completed_at_utc='2026-11-12T15:59:00Z',
                            games=self.games + [self.upcoming])
        self.row = dict(market_id='123', event_slug='nba-tor-phi-2026-11-12', outcome_0_team='PHI',
                        outcome_1_team='TOR', game_start_utc='2026-11-13T00:00:00Z', identity_status='PASS')

    def test_predicts_correct_outcome_and_marks_limits(self):
        preds, checks, _ = forecast([self.row], self.dataset, self.now, min_team_games=5)
        self.assertEqual(len(preds), 1)
        self.assertLess(preds[0]['probability'], .5)
        self.assertEqual(preds[0]['team'], 'PHI')
        self.assertTrue(preds[0]['schedule_verified'])
        self.assertFalse(preds[0]['execution_allowed'])
        self.assertEqual(preds[0]['venue_assumption'], 'NAMED_HOME_ASSUMED')

    def test_already_started_not_predicted(self):
        self.upcoming['start_utc'] = '2026-11-12T15:00:00Z'
        self.row['game_start_utc'] = self.upcoming['start_utc']
        preds, checks, _ = forecast([self.row], self.dataset, self.now, min_team_games=5)
        self.assertFalse(preds)
        self.assertEqual(checks[0]['reason'], 'PREGAME_ONLY_GAME_ALREADY_STARTED')

    def test_same_day_results_not_used(self):
        added = dict(self.games[0], game_id='today', date='2026-11-12', home_score=10, away_score=200)
        before = forecast([self.row], self.dataset, self.now, min_team_games=5)[0][0]['probability']
        self.dataset['games'].append(added)
        after = forecast([self.row], self.dataset, self.now, min_team_games=5)[0][0]['probability']
        self.assertEqual(before, after)

    def test_insufficient_history(self):
        preds, checks, _ = forecast([self.row], self.dataset, self.now)
        self.assertFalse(preds)
        self.assertEqual(checks[0]['reason'], 'INSUFFICIENT_TEAM_HISTORY')

    def test_asset_update_time_overrides_recent_download_time(self):
        self.upcoming['source_updated_at_utc'] = '2026-11-01T00:00:00Z'
        preds, checks, _ = forecast([self.row], self.dataset, self.now, min_team_games=5)
        self.assertFalse(preds)
        self.assertEqual(checks[0]['reason'], 'SCHEDULE_SNAPSHOT_STALE')

    def test_incomplete_source_is_not_accepted(self):
        self.dataset['pagination_complete'] = False
        with self.assertRaises(ValueError): forecast([self.row], self.dataset, self.now)

    def test_old_history_rejected(self):
        for g in self.games: g['date'] = g['date'].replace('2026-', '2025-')
        with self.assertRaises(ValueError): forecast([self.row], self.dataset, self.now)

    def test_stale_schedule_rejected(self):
        self.upcoming['fetched_at_utc'] = '2026-11-01T00:00:00Z'
        preds, checks, _ = forecast([self.row], self.dataset, self.now, min_team_games=5)
        self.assertFalse(preds)
        self.assertEqual(checks[0]['reason'], 'SCHEDULE_SNAPSHOT_STALE')


if __name__ == '__main__': unittest.main()
