import unittest

import numpy as np

from nba_rotation_close_game import minutes_label, projected_minutes


class RotationLabelTests(unittest.TestCase):
    def test_reverses_substitution_before_anchor(self):
        left=('a','b','c','d','e')
        right=('f','g','h','i','j')
        changed=('k','b','c','d','e')
        play=dict(home_team_id='H',away_team_id='A',team_id='H',type_text='Substitution',
                  athlete_id_1='k',athlete_id_2='a',shooting_play=False)
        quiet=dict(play,type_text='Timeout',athlete_id_1=None,athlete_id_2=None)
        states=[dict(period=2,seconds_left=660,on_court=(changed,right)),
                dict(period=2,seconds_left=540,on_court=(changed,right))]
        home,away=minutes_label(2,[play,quiet],states)
        self.assertEqual(home[left[0]],1.)
        self.assertEqual(home['k'],2.)
        self.assertEqual(sum(home.values()),15.)
        self.assertEqual(sum(away.values()),15.)

    def test_missing_anchor_does_not_become_zero_minutes(self):
        self.assertIsNone(minutes_label(2,[{}],[dict(period=2,seconds_left=550,on_court=None)]))

    def test_projection_conserves_team_minutes(self):
        prediction=projected_minutes([-2,1,2,4,5,12,8])
        self.assertAlmostEqual(prediction.sum(),15.)
        self.assertTrue(np.all((prediction>=0)&(prediction<=3)))
