import unittest
from collections import Counter, defaultdict

import numpy as np

from nba_three_layer_depth import adjusted_ratings, update_exposure


class PlayerExposureTests(unittest.TestCase):
    def test_lineup_does_not_inherit_minutes_across_periods(self):
        lineup = (('a','b','c','d','e'),('v','w','x','y','z'))
        previous = dict(period=1,seconds_left=5,score=(24,22),on_court=lineup)
        elapsed = Counter()
        stints = defaultdict(lambda:np.zeros(2))
        update_exposure(dict(period=2,seconds_left=719,score=(24,22)),previous,elapsed,stints)
        self.assertFalse(elapsed)
        self.assertFalse(stints)

    def test_adjusted_ratings_use_signed_lineups(self):
        sides = (('a','b','c','d','e'),('v','w','x','y','z'))
        ratings = adjusted_ratings([(sides,600,12),(sides[::-1],600,-12)])
        self.assertGreater(ratings['a'],0)
        self.assertLess(ratings['v'],0)
