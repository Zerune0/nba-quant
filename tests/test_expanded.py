import importlib.util
import unittest
from datetime import datetime, timedelta, timezone

from nba_injury_index import decision_eligible
from nba_history_data import legacy_normalize


class TimeAndIdentityTests(unittest.TestCase):
    def test_injury_cutoff_uses_exact_minute(self):
        start=datetime(2025,11,1,23,tzinfo=timezone.utc)
        self.assertTrue(decision_eligible(start-timedelta(hours=1),start))
        self.assertFalse(decision_eligible(start-timedelta(minutes=59),start))

    def test_legacy_name_requires_matching_franchise_id(self):
        with self.assertRaisesRegex(ValueError,'franchise'):
            legacy_normalize({'home_abbreviation':'NJ','home_id':'3','home_display_name':'New Jersey Nets'},2011,None,None)


@unittest.skipUnless(all(importlib.util.find_spec(p) for p in ('pyarrow','lightgbm','xgboost')),'research dependencies')
class ExpandedResearchTests(unittest.TestCase):
    def test_no_target_in_predictors(self):
        from nba_walkforward import PREDICTORS,pregame
        row={k:0 for k in PREDICTORS}
        future=dict(result=1,margin_label=20,quarter_margins=[2,10,7],minutes=48)
        self.assertEqual(pregame([row|future]),[row])

    def test_selection_rejects_evaluation_season(self):
        from nba_walkforward import select
        with self.assertRaisesRegex(ValueError,'preceding'):
            select({2025:[],2026:[],2027:[]},2027,3,['elo'])

    def test_previous_game_blocks_future_game(self):
        from nba_expanded_forecast import fixtures
        now=datetime(2026,11,29,3,tzinfo=timezone.utc)
        previous=dict(game_id='1',date='2026-11-28',home='ORL',away='WAS',start_utc='2026-11-29T00:00:00+00:00',status='scheduled')
        game=dict(game_id='2',date='2026-11-29',home='DET',away='ORL',start_utc='2026-11-29T23:00:00+00:00',status='scheduled')
        ok,skips=fixtures([game,previous],game['date'],now)
        self.assertFalse(ok)
        self.assertIn('1',skips['2'])
        self.assertEqual(fixtures([game],game['date'],now)[0],[game])

    def test_consistent_player_stat_basis(self):
        import pyarrow as pa
        from nba_turnover_view import player_totals
        rows=[dict(game_id='x',team_id=17,athlete_id=i,minutes=25,points=12,turnovers=2) for i in range(5)]
        self.assertEqual(player_totals(pa.Table.from_pylist(rows+rows)),{('x',17):(60,10)})
        rows[2]['turnovers']=None
        self.assertEqual(player_totals(pa.Table.from_pylist(rows)),{})

class SettlementTests(unittest.TestCase):
    def test_reconciles_retained_forecasts_from_later_scoreboard(self):
        import json
        from pathlib import Path
        from nba_forward_compare import reconcile
        root=Path(__file__).resolve().parents[1]/'experiments/2026-11-28-expanded'
        receipt=root/'settlement-source-20261129/receipt.json'
        observed=datetime.fromisoformat(json.loads(receipt.read_bytes())['received_at'])
        result=reconcile(root/'forward-20261129',root/'forecast-anchor.json',receipt,observed)
        self.assertEqual(result['n_scored'],9)
        self.assertEqual(result['scores']['lightgbm']['hits'],5)
        self.assertEqual(result['scores']['logistic']['hits'],5)
        self.assertEqual(result['unresolved'],{})

    def test_rejects_settlement_before_observation(self):
        from pathlib import Path
        from nba_forward_compare import reconcile
        root=Path(__file__).resolve().parents[1]/'experiments/2026-11-28-expanded'
        with self.assertRaisesRegex(ValueError,'future'):
            reconcile(root/'forward-20261129',root/'forecast-anchor.json',
                      root/'settlement-source-20261129/receipt.json',datetime(2026,11,28,tzinfo=timezone.utc))
