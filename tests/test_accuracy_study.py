import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec('xgboost') and importlib.util.find_spec('pyarrow'),
                     'research environment required')
class AccuracyStudyTests(unittest.TestCase):
    def test_box_only_changes_later_predictions(self):
        from nba_accuracy_study import add_history
        rows=[dict(game_id=str(d), date=f'2025-01-0{d}', season=2025, home='BOS', away='NYK', neutral=False)
              for d in (1,2,3)]
        games={r['game_id']:dict(home='BOS',away='NYK',home_score=110,away_score=100) for r in rows}
        line=dict(field_goals_attempted=85,field_goals_made=40,three_point_field_goals_made=10,
                  free_throws_attempted=20,offensive_rebounds=8,defensive_rebounds=30,total_turnovers=13)
        boxes={gid:{'BOS':dict(line,team_score=110),'NYK':dict(line,team_score=100)} for gid in games}
        add_history(rows,games,boxes)
        original=[r['team_history'].tolist() for r in rows]
        boxes['2']['BOS']['field_goals_made']=30
        add_history(rows,games,boxes)
        self.assertEqual(original[:2],[r['team_history'].tolist() for r in rows[:2]])
        self.assertNotEqual(original[2],rows[2]['team_history'].tolist())

    def test_unmatched_box_is_excluded_from_history(self):
        from nba_accuracy_study import add_history
        rows=[dict(game_id='g',season=2025,date='2025-01-01',home='BOS',away='NYK',neutral=False)]
        games={'g':dict(home='BOS',away='NYK',home_score=110,away_score=100)}
        self.assertEqual(add_history(rows,games,{}),{'missing_or_inconsistent_box':1})
        self.assertEqual(rows[0]['team_history'].tolist(),[0.]*5)
