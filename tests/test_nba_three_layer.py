import importlib.util
import unittest
from collections import defaultdict


@unittest.skipUnless(all(importlib.util.find_spec(k) for k in ('numpy','pyarrow','lightgbm','xgboost')),
                     'research dependencies')
class ThreeLayerTests(unittest.TestCase):
    def test_player_rating_uses_only_players_in_current_lineup(self):
        import numpy as np
        from nba_three_layer import player_features
        totals={1:(100,40,100),2:(100,-40,0)}
        season={1:(20,10,30)}
        rotations=defaultdict(list)
        prior=player_features(('H','A'),totals,season,rotations,((1,),(2,)))
        following=player_features(('H','A'),totals,season,rotations,((2,),(1,)))
        np.testing.assert_allclose(prior,-following)
        self.assertGreater(prior[2],0)
        self.assertEqual(player_features(('H','A'),totals,season,rotations).tolist(),[0.]*4)

    def test_same_game_and_label_across_layer_designs(self):
        from nba_three_layer import vectors
        rows=[('a',[1],[2],[3],0,2),('a',[4],[5],[6],0,1)]
        team,y,ids=vectors(rows,'team',5,1)
        player,p_y,p_ids=vectors(rows,'player',5,1)
        self.assertEqual(team.tolist(),player[:,:1].tolist())
        self.assertEqual(y.tolist(),p_y.tolist())
        self.assertEqual(ids.tolist(),p_ids.tolist())
