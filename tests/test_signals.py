import unittest
from datetime import datetime, timezone
from nba_signals import compare


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.now = datetime(2026, 11, 12, 16, 0, tzinfo=timezone.utc)
        self.row = dict(market_id='123', game='A vs B', outcome_0_team='TOR',
                        event_slug='nba-tor-phi-2026-11-12', identity_status='PASS', quote_status='PASS',
                        fetched_at_utc='2026-11-12T15:59:00Z', outcome_0_ask='.26', outcome_0_price='.255')
        # Synthetic probability used only to test arithmetic, not a real forecast.
        self.prediction = dict(market_id='123', team='TOR', event_slug=self.row['event_slug'],
                               probability=.30, model_id='synthetic-test',
                               generated_at_utc='2026-11-12T15:58:00Z', data_cutoff_utc='2026-11-12T15:57:00Z')

    def test_no_model_means_no_probability_or_signal(self):
        r = compare(self.row, None, self.now)
        self.assertIsNone(r['model_probability'])
        self.assertEqual(r['comparison'], 'NOT_EVALUATED')

    def test_uses_ask_not_display_price_and_never_allows_execution(self):
        r = compare(self.row, self.prediction, self.now)
        self.assertEqual(r['gross_edge_per_share'], .04)
        self.assertFalse(r['execution_allowed'])

    def test_wrong_team(self):
        self.prediction['team'] = 'PHI'
        self.assertEqual(compare(self.row, self.prediction, self.now)['comparison'], 'NOT_EVALUATED')

    def test_stale_input(self):
        self.assertEqual(compare(self.row, self.prediction, self.now, 30)['reason'], 'INPUT_TOO_OLD')

    def test_model_after_quote_is_rejected(self):
        self.prediction['generated_at_utc'] = '2026-11-12T16:00:00Z'
        self.assertEqual(compare(self.row, self.prediction, self.now)['reason'], 'INVALID_TIME_ORDER')

    def test_bad_probability(self):
        for p in (True, -1, 2, float('nan'), float('inf')):
            self.prediction['probability'] = p
            self.assertEqual(compare(self.row, self.prediction, self.now)['comparison'], 'NOT_EVALUATED')

    def test_live_game_is_rejected(self):
        self.row['live'] = 'True'
        self.assertEqual(compare(self.row, self.prediction, self.now)['reason'], 'PREGAME_MODEL_NOT_FOR_LIVE_GAME')

    def test_wrong_market_id_is_rejected(self):
        self.prediction['market_id'] = 'different'
        self.assertEqual(compare(self.row, self.prediction, self.now)['reason'], 'MARKET_ID_MISMATCH')

    def test_started_game_is_rejected(self):
        self.row['game_start_utc'] = '2026-11-12T15:00:00Z'
        self.assertEqual(compare(self.row, self.prediction, self.now)['reason'], 'PREGAME_MODEL_GAME_ALREADY_STARTED')

    def test_review_market_is_not_used(self):
        self.row['identity_status'] = 'REVIEW'
        self.assertEqual(compare(self.row, self.prediction, self.now)['reason'], 'MARKET_REQUIRES_REVIEW')

    def test_schedule_changed_between_discovery_and_quote(self):
        self.prediction.update(schedule_verified=True,source_game_id='synthetic',game_start_utc='2026-11-13T00:00:00Z')
        self.row['game_start_utc']='2026-11-14T00:00:00Z'
        self.assertEqual(compare(self.row,self.prediction,self.now)['reason'],'SCHEDULE_CHANGED_AFTER_FORECAST')

    def test_new_market_time_cannot_hide_started_independent_game(self):
        self.prediction.update(schedule_verified=True,source_game_id='synthetic',game_start_utc='2026-11-12T15:59:00Z')
        self.row['game_start_utc']='2026-11-13T00:00:00Z'
        self.assertEqual(compare(self.row,self.prediction,self.now)['reason'],'INDEPENDENT_GAME_ALREADY_STARTED')

    def test_verified_schedule_needs_both_start_times(self):
        self.prediction.update(schedule_verified=True,source_game_id='synthetic',game_start_utc='2026-11-13T00:00:00Z')
        self.assertEqual(compare(self.row,self.prediction,self.now)['reason'],'VERIFIED_SCHEDULE_FIELDS_MISSING')


if __name__ == '__main__':
    unittest.main()
