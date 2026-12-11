import importlib.util
import unittest


@unittest.skipUnless(all(importlib.util.find_spec(k) for k in ('pyarrow','lightgbm','xgboost')),
                     'research dependencies')
class AdvancedPeriodTests(unittest.TestCase):
    def test_future_margin_and_label_never_enter_model_features(self):
        import numpy as np
        from nba_advanced_period_models import vectors
        row=('g',[.2,1,3],[2.],{'0.25':[1.],'0.5':[2.]},0,1,2,-8,0,
             [dict(clock=1,home={'points':2},away={})])
        edit=row[:4]+(1,2,2,18,3)+row[9:]
        for target in ('game','next_period'):
            a=vectors([row],target)
            b=vectors([edit],target)
            np.testing.assert_array_equal(a[0],b[0])
            np.testing.assert_array_equal(a[1],b[1])
            self.assertNotEqual(a[2][0],b[2][0])
            self.assertNotEqual(a[5][0],b[5][0])

    def test_fit_weights_equalize_games_with_different_overtime_counts(self):
        from nba_advanced_period_models import same_game_weights
        ids=['a','a','a','b','b','b','b','b']
        w=same_game_weights(ids)
        self.assertAlmostEqual(sum(w[:3]),sum(w[3:]))

    def test_forward_settlement_keeps_first_boundary_for_both_targets(self):
        from nba_advanced_period_live import paired_rows
        final = dict(start='2026-12-12T01:00:00+00:00',
                     received_at='2026-12-12T03:30:00+00:00',final_score=[101,100],
                     period_finals={'2':[25,25]})
        first = dict(period=1,seconds_left=0,prospective=True,
                     received_at='2026-12-12T01:30:00+00:00',event_sha256='first',
                     layers={'next_period':2,'advanced':{'game':{},'next_period':{}}})
        repeated = dict(first,event_sha256='revised',received_at='2026-12-12T01:31:00+00:00')
        paired = paired_rows([first,repeated],final,'game')
        self.assertEqual(len(paired),1)
        self.assertEqual(paired[0]['event_sha256'],'first')
        self.assertEqual(paired[0]['labels'],{'game':1,'next_period':1})
