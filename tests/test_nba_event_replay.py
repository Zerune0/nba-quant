import unittest

from nba_event_replay import replay


def event(seq, clock, score, period=1):
    return dict(game_id=1, sequence_number=seq, period_number=period, clock_display_value=clock,
                home_team_id=10, away_team_id=20, team_id=10, home_score=score, away_score=0,
                type_text='Jump Shot', shooting_play=True, scoring_play=bool(score))


class EventReplayTests(unittest.TestCase):
    def test_future_events_leave_prefix_unchanged(self):
        prefix=[event(1,'11:05',0),event(2,'11:05',2)]
        complete=list(replay(prefix+[event(3,'0:00',12),event(4,'11:59',14,2)]))
        self.assertEqual(complete[:2],list(replay(prefix)))
        self.assertEqual(complete[1]['game_stats'][0]['field_goal_attempts'],2)
        self.assertEqual(complete[-1]['period_score'],(2,0))

    def test_regressing_clock_or_score_is_rejected(self):
        for future in (event(2,'11:06',2),event(2,'11:04',0)):
            with self.assertRaises(ValueError):
                list(replay([event(1,'11:05',2),future]))
