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

    def test_live_lineup_can_recover_from_confirmed_substitutions_after_break(self):
        from nba_event_replay import replay
        def make(n,quarter,clock,team=1,enter=None,leave=None):
            return dict(game_id='g',sequence_number=n,period_number=quarter,
                clock_display_value=clock,home_team_id=1,away_team_id=2,
                home_score=0,away_score=0,team_id=team,
                type_text='Substitution' if enter else 'Timeout',shooting_play=False,
                scoring_play=False,athlete_id_1=enter,athlete_id_2=leave)
        events=[make(1,1,'0:00'),make(2,2,'12:00')]
        for i in range(10):
            events.append(make(i+3,2,'11:00',1+i//5,100+i,200+i))
        first={1:{1,2,3,4,5},2:{6,7,8,9,10}}
        states=list(replay(events,first,recover_lineups=True))
        self.assertIsNone(states[1]['on_court'])
        self.assertIsNone(states[-2]['on_court'])
        self.assertEqual(states[-1]['on_court'],(tuple(range(100,105)),tuple(range(105,110))))
        self.assertEqual(states[:-1],list(replay(events[:-1],first,recover_lineups=True)))
