import importlib.util
import unittest
from pathlib import Path
from unittest.mock import patch

from nba_paper import eligible_levels, strategy
from sdv_data import normalize_sdv


def quote(gid='one',now='2026-01-01T20:00:00Z',close='2026-01-02T03:00:00Z',payout=1):
    return dict(timing='first_half_hour',game_id=gid,received=now,settled_at=close,token=gid,team='BOS',
                start='2026-01-01T23:00:00Z',asks=[[.5,5],[.55,500]],p=.80,payout=payout)


class MarketTests(unittest.TestCase):
    def test_no_real_fills_leaves_money_metrics_null(self):
        for rows in ([],[dict(quote(),p=.40)]):
            r=strategy(rows,'first_half_hour',.03,'fixed_10',.01,.01)
            self.assertIsNone(r['profit'])
            self.assertIsNone(r['max_realized_drawdown'])

    def test_depth_fee_slippage_and_duplicate_game(self):
        q=quote()
        r=strategy([q,q],'first_half_hour',.03,'fixed_10',.01,.01)
        order=r['ledger'][0]
        self.assertEqual(r['orders'],1)
        self.assertEqual(order['fills'][0]['shares'],5)
        self.assertAlmostEqual(order['cost'],10)
        expected=5+(10-5*.51*1.01)/(.56*1.01)
        self.assertAlmostEqual(r['profit'],expected-10)

    def test_concurrent_risk_cannot_reuse_unsettled_cash(self):
        r=strategy([quote('a',payout=0),quote('b',payout=0)],'first_half_hour',.03,'fixed_10',0.,0.,starting=12)
        self.assertEqual(r['orders'],2)
        self.assertEqual(r['profit'],-12)
        self.assertEqual(r['max_realized_drawdown'],1)

    def test_missing_settlement_and_poststart(self):
        r=strategy([quote(close=None,payout=None),quote('b',now='2026-01-02T00:00:00Z')],
                   'first_half_hour',.03,'fixed_10',0,0)
        self.assertEqual(r['orders'],1)
        self.assertEqual(r['unsettled'],1)
        self.assertIsNone(r['return_fraction'])

    def test_invalid_levels_rejected(self):
        self.assertFalse(eligible_levels([{'price':.5,'size':float('nan')}]))
        self.assertFalse(eligible_levels([{'price':.5,'size':2}]*2))

    def test_durant_all_star_teams(self):
        with self.assertRaisesRegex(ValueError,'ALL_STAR_EXCLUDED'):
            normalize_sdv(dict(home_abbreviation='DUR',away_abbreviation='LEB'),2021,'','')


@unittest.skipUnless(importlib.util.find_spec('xgboost') and importlib.util.find_spec('pyarrow'),'research environment required')
class StudyTests(unittest.TestCase):
    def test_score_or_box_from_current_game_cannot_change_own_features(self):
        from study_features import build
        def game(day,h,a):
            return dict(game_id=str(day),date=f'2026-01-0{day}',start_utc=f'2026-01-0{day}T23:00Z',
                        home='BOS',away='NYK',season=2026,status='final',home_score=h,away_score=a)
        games=[game(1,100,90),game(2,90,100),game(3,99,89)]
        with patch('study_features.inputs',return_value=(games,{},{})):
            first=build(Path('.'),'2026-01-03')
        games[1].update(home_score=140,away_score=90)
        with patch('study_features.inputs',return_value=(games,{},{})):
            other=build(Path('.'),'2026-01-03')
        a,b=dict(first[1]),dict(other[1])
        self.assertNotEqual(a.pop('result'),b.pop('result'))
        self.assertEqual(a,b)
        self.assertNotEqual(first[2]['elo'],other[2]['elo'])

    def test_quarter_order_and_clock_features(self):
        from study_features import quarter_values
        from study_models import live_x
        self.assertEqual(quarter_values("[{'value': 1, 'period': 2}]"),[])
        self.assertEqual(quarter_values("[{'value': 1} {'value': 2}]"),[1,2])
        row=dict(elo_logit=.3,quarter_margins=[1,2,3])
        before=live_x([row],1)
        row['quarter_margins'][2]=100
        self.assertTrue((before==live_x([row],1)).all())

    def test_old_box_rotation_minutes_and_in_game_margin(self):
        from study_features import rotation
        from nba_clock import design
        box={k:(48,20,'PG' if k==0 else 'C',True) for k in range(5)}
        rate=(18+20)/(40+48)
        projection=rotation([box],1)
        self.assertAlmostEqual(sum(projection.values()),240*rate)
        self.assertAlmostEqual(projection['guard'],48*rate)
        self.assertLess(design([0],[5],[2000])[0,1],design([0],[5],[100])[0,1])

    def test_missing_roster_fallback(self):
        from study_models import matrix, Config
        r=dict(elo_logit=0,rest=1,b2b=0,neutral=0,form10=20,roster3=0,player3=-2000)
        self.assertEqual(matrix([r],Config('logistic'))[0,4],1.)
