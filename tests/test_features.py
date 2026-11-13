import unittest
from nba_feature_study import feature_stream,fit,predict,solve


class FeatureStudyTests(unittest.TestCase):
    def games(self):
        return [dict(game_id='a',date='2025-01-01',season=2025,home='TOR',away='PHI',home_score=110,away_score=100,neutral=False),
                dict(game_id='b',date='2025-01-02',season=2025,home='PHI',away='TOR',home_score=90,away_score=110,neutral=False)]

    def test_future_score_not_used_in_features(self):
        games=self.games();before=feature_stream(games)
        games[1]['home_score']=500;after=feature_stream(games)
        self.assertEqual([r['features'] for r in before],[r['features'] for r in after])

    def test_past_margin_and_back_to_back_features(self):
        rows=feature_stream(self.games())
        self.assertEqual(rows[0]['features'][3],0)
        self.assertEqual(rows[1]['features'][3],-1.)
        self.assertEqual(rows[1]['features'][4],0.)

    def test_linear_solver(self):
        x=solve([[2,1],[1,3]],[1,2])
        self.assertAlmostEqual(x[0],.2);self.assertAlmostEqual(x[1],.6)

    def test_fit_handles_constant_extra_feature(self):
        rows=[dict(features=[1.,float(i%2),0.,0.,0.,0.],result=(i//2)%2) for i in range(200)]
        model=fit(rows,[0,1,2,3])
        self.assertTrue(model['converged'])
        self.assertTrue(0<predict(rows[0],model)<1)

    def test_duplicate_team_same_day_rejected(self):
        games=self.games();games[1]['date']=games[0]['date']
        with self.assertRaises(ValueError):feature_stream(games)

    def test_regularized_objective_stationary_on_varied_data(self):
        rows=[dict(features=[1.,(i%17-8)/4,(i%5-2)/3,0.,float(i%3==0),0.],
                   result=int(i%7<4)) for i in range(500)]
        model=fit(rows,list(range(6)))
        self.assertLess(model['maximum_absolute_gradient'],model['gradient_tolerance'])

    def test_nonfinite_input_rejected(self):
        rows=[dict(features=[1.,float('nan')],result=i%2) for i in range(100)]
        with self.assertRaises(ValueError):fit(rows,[0,1])

    def test_minimum_fit_sample(self):
        with self.assertRaises(ValueError):fit([], [0,1])


if __name__=='__main__':unittest.main()
