import unittest
from nba_identity import identity, quote_issues
from nba_readonly import rows_for, select_game


class IdentityTests(unittest.TestCase):
    def setUp(self):
        self.market = dict(id='m1', question='Raptors vs. 76ers', outcomes=['Raptors', '76ers'],
                           sportsMarketType='moneyline', active=True, price=.25, bestBid=.24, bestAsk=.26)
        self.event = dict(id='e1', slug='nba-tor-phi-2026-11-12', title='Raptors vs. 76ers',
                          game=dict(startTime='2026-11-13T00:00:00Z', teams=[dict(abbr='TOR'), dict(abbr='PHI')]),
                          markets=[self.market])

    def test_utc_date_differs_from_new_york(self):
        result = identity(self.event, self.market)
        self.assertEqual(result['identity_status'], 'PASS')
        self.assertEqual(result['game_start_et'], '2026-11-12T19:00:00-05:00')
        self.assertFalse(result['schedule_verified'])

    def test_reversed_outcomes_keep_quote_direction(self):
        self.market['outcomes'].reverse()
        row = rows_for(self.event, 'observed')[0]
        self.assertEqual(row['outcome_0_team'], 'PHI')
        self.assertEqual(row['outcome_0_ask'], .26)
        self.assertEqual(row['identity_status'], 'PASS')

    def test_wrong_team_requires_review(self):
        self.market['outcomes'][0] = 'Knicks'
        self.assertIn('TEAM_MISMATCH', identity(self.event, self.market)['identity_issues'])

    def test_duplicate_unknown_and_missing_time(self):
        self.market['outcomes'] = ['Raptors', 'Raptors']
        self.event['game']['startTime'] = '2026-11-12T19:00:00'
        result = identity(self.event, self.market)
        self.assertIn('UNKNOWN_OR_DUPLICATE_TEAM', result['identity_issues'])
        self.assertIn('INVALID_START_TIME', result['identity_issues'])

    def test_bad_quotes(self):
        for value in (None, float('nan'), float('inf'), -.1, 1.1, True):
            self.market['bestBid'] = value
            self.assertEqual(quote_issues(self.market), 'MISSING_OR_INVALID_QUOTE')
        self.market['bestBid'] = .9
        self.assertEqual(quote_issues(self.market), 'CROSSED_QUOTE')

    def test_no_futures_props_or_finished_games(self):
        self.assertFalse(select_game({'slug': 'nba-2027-champion'}))
        self.event['game']['ended'] = True
        self.assertFalse(select_game(self.event))
        self.market['sportsMarketType'] = 'spreads'
        self.assertEqual(rows_for(self.event, 'observed'), [])

    def test_period_moneyline_excluded(self):
        self.market['question'] = 'Raptors vs. 76ers: First Half'
        self.assertEqual(rows_for(self.event, 'observed'), [])

    def test_summer_timezone(self):
        self.event['slug'] = 'nba-tor-phi-2026-06-12'
        self.event['game']['startTime'] = '2026-06-13T00:00:00Z'
        self.assertEqual(identity(self.event, self.market)['game_start_et'], '2026-06-12T20:00:00-04:00')


if __name__ == '__main__':
    unittest.main()
