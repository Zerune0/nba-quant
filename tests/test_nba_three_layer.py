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

    def test_actor_evidence_never_assumes_previous_period_lineup(self):
        from nba_event_replay import replay
        start=dict(game_id='g',home_team_id=1,away_team_id=2,home_score=0,away_score=0,
                   period_number=1,sequence_number=1,clock_display_value='0:00',team_id=1,
                   type_text='End Period',shooting_play=False,scoring_play=False)
        second=dict(start,period_number=2,sequence_number=2,clock_display_value='12:00',
                    type_text='Defensive Rebound',athlete_id_1=1)
        initial={1:{1,2,3,4,5},2:{6,7,8,9,10}}
        rows=list(replay([start,second],initial,recover_lineups=True,actor_evidence=True))
        self.assertTrue(rows[0]['lineup_known'])
        self.assertIsNone(rows[1]['on_court'])

    def test_injury_sidecar_rejects_late_issuance_before_data_read(self):
        from datetime import datetime, timezone
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from nba_injury_forward import issue
        from study_sources import record
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            baseline=root/'baseline.json'
            index=root/'index.json'
            record(baseline,{'game_id':'1','start_utc':'2026-12-11T03:00:00+00:00'})
            record(index,{})
            with self.assertRaisesRegex(ValueError,'freeze window'):
                issue(index,root,baseline,root/'result.json',
                      now=datetime(2026,12,11,2,30,tzinfo=timezone.utc))
