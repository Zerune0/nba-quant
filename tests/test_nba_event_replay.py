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

    def test_scoreless_substitution_clock_adjustment_is_prefix_only(self):
        start=event(1,'9:55',2)
        change=event(2,'10:01',2)
        change.update(type_text='Substitution',shooting_play=False,scoring_play=False)
        states=list(replay([start,change]))
        self.assertEqual(states[1]['seconds_left'],595)
        self.assertTrue(states[1]['adjusted_clock'])
        self.assertEqual(states[:1],list(replay([start])))

    def test_archive_play_order_can_differ_from_provider_sequence(self):
        from nba_event_replay import ordered
        first=dict(event(100,'11:00',0),game_play_number=1)
        second=dict(event(2,'10:59',2),game_play_number=2)
        states=list(replay(ordered([second,first])))
        self.assertEqual([s['score'] for s in states],[(0,0),(2,0)])

    def test_possession_uses_only_current_event_and_preserves_unknown(self):
        from nba_event_replay import possession_after
        self.assertEqual(possession_after('defensive rebound',1,False,False),1)
        self.assertEqual(possession_after('lost ball turnover',-1,False,False),1)
        self.assertEqual(possession_after('jump shot',1,True,True),-1)
        self.assertEqual(possession_after('jump shot',1,True,False),0)
        self.assertEqual(possession_after('free throw',1,True,True),0)
        self.assertEqual(possession_after('defensive rebound',None,False,False),0)

    def test_lineup_stops_at_period_boundary_and_future_swap_does_not_change_prefix(self):
        start=dict(event(1,'10:00',0),type_text='Personal Foul',shooting_play=False)
        swap=dict(event(2,'10:00',0),type_text='Substitution',shooting_play=False,
                  athlete_id_1=6,athlete_id_2=5)
        end=event(3,'0:00',0)
        next_period=event(4,'12:00',0,2)
        lineups={10:{1,2,3,4,5},20:{11,12,13,14,15}}
        ratings={6:2.5}
        states=list(replay([start,swap,end,next_period],lineups,ratings))
        self.assertEqual(states[:1],list(replay([start],lineups,ratings)))
        self.assertEqual(states[0]['period_stats'][0]['fouls'],1)
        self.assertEqual(states[1]['lineup_margin'],2.5)
        self.assertFalse(states[-1]['lineup_known'])
        self.assertEqual(states[-1]['period_stats'][0]['fouls'],0)

    def test_live_score_correction_applies_at_receipt_without_rewriting_prefix(self):
        first=event(1,'11:50',2)
        corrected=dict(event(2,'11:50',1),type_text='Full Timeout',shooting_play=False,scoring_play=False)
        rows=list(replay([first,corrected],allow_score_corrections=True))
        self.assertEqual(rows[:1],list(replay([first],allow_score_corrections=True)))
        self.assertEqual(rows[1]['score'],(1,0))
        self.assertEqual(rows[1]['period_stats'][0]['points'],1)
        self.assertTrue(rows[1]['score_correction'])
        with self.assertRaises(ValueError):
            list(replay([first,corrected]))
