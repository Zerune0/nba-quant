import importlib.util
import unittest


@unittest.skipUnless(all(importlib.util.find_spec(name) for name in ('pyarrow','lightgbm','xgboost')),
                     'research dependencies')
class EventComparisonTests(unittest.TestCase):
    def test_equal_game_weight_for_paired_loss(self):
        import numpy as np
        from nba_event_comparison import paired_interval
        y=np.array([0,0,0,0])
        ids=np.array(['a','a','a','b'])
        baseline=np.array([[.5,.5]]*4)
        candidate=np.array([[.25,.75]]*3+[[1.,0.]])
        result=paired_interval(y,ids,candidate,baseline)
        self.assertAlmostEqual(result['delta'],0.)
        self.assertLess(result['interval'][0],0.)
        self.assertGreater(result['interval'][1],0.)
