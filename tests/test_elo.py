import unittest
import tempfile
from pathlib import Path
from nba_elo_baseline import evaluate, metrics, win_probability, load_games


class EloTests(unittest.TestCase):
    def games(self):
        return [dict(game_id='a', date='2012-01-01', season=2012, a='A', b='B', neutral=False, result=1),
                dict(game_id='b', date='2013-01-01', season=2013, a='A', b='B', neutral=False, result=1),
                dict(game_id='c', date='2013-01-02', season=2013, a='A', b='B', neutral=False, result=0)]

    def test_home_advantage(self):
        self.assertEqual(win_probability(1500, 1500, 0), .5)
        self.assertGreater(win_probability(1500, 1500), .5)

    def test_future_results_cannot_change_earlier_prediction(self):
        games = self.games()
        _, original = evaluate(games)
        games[-1]['result'] = 1
        _, changed = evaluate(games)
        self.assertEqual([r['probability'] for r in original], [r['probability'] for r in changed])

    def test_previous_test_result_can_update_next_prediction(self):
        games = self.games()
        _, original = evaluate(games)
        games[1]['result'] = 0
        _, changed = evaluate(games)
        self.assertEqual(original[0]['probability'], changed[0]['probability'])
        self.assertNotEqual(original[1]['probability'], changed[1]['probability'])

    def test_same_day_result_not_used(self):
        games = self.games()
        games[2]['date'] = games[1]['date']
        _, original = evaluate(games)
        games[1]['result'] = 0
        _, changed = evaluate(games)
        self.assertEqual(original[1]['probability'], changed[1]['probability'])

    def test_metrics(self):
        self.assertAlmostEqual(metrics([(.5, 1), (.5, 0)])['brier'], .25)
        self.assertEqual(metrics([(.5, 1), (.5, 1)])['accuracy'], .5)

    def test_loader_deduplicates_and_does_not_use_supplied_elo(self):
        text = ('lg_id,_iscopy,game_id,fran_id,opp_fran,pts,opp_pts,game_location,date_game,year_id,elo_n,forecast\n'
                'NBA,0,abc,A,B,90,100,A,11/12/2012,2013,999999,not-a-number\n'
                'NBA,1,abc,B,A,100,90,H,11/12/2012,2013,999999,not-a-number\n')
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'games.csv'
            path.write_text(text)
            games = load_games(path)
        self.assertEqual(len(games), 1)
        self.assertEqual(games[0]['a'], 'B')
        self.assertEqual(games[0]['result'], 1)

    def test_training_history_required(self):
        with self.assertRaises(ValueError):
            evaluate(self.games()[1:])


if __name__ == '__main__':
    unittest.main()
