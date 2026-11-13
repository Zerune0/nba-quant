import unittest
from nba_resolution_audit import judge


class ResolutionTests(unittest.TestCase):
    def setUp(self):
        self.game=dict(game_id='g',home='PHI',away='TOR',status='final',home_score=110,away_score=100)
        self.market=dict(id='123',eventSlug='nba-tor-phi-2026-11-12',outcomes=['Raptors','76ers'],
                         sportsMarketType='moneyline',question='Raptors vs. 76ers',eventTitle='Raptors vs. 76ers',resolved=True,payout=[0,1])

    def check(self):return judge(self.market,self.game,self.market['eventSlug'])

    def test_agreement_is_not_league_cash_settlement(self):
        r=self.check()
        self.assertEqual(r['status'],'AGREES')
        self.assertFalse(r['league_cash_settlement_verified'])

    def test_split_is_not_a_binary_result(self):
        self.market['payout']=[.5,.5]
        self.assertEqual(self.check()['status'],'SPLIT_OR_REFUND')

    def test_pending_and_disagreement_are_explicit(self):
        self.market['resolved']=False
        self.assertEqual(self.check()['status'],'PENDING')
        self.market['resolved']=True;self.market['payout']=[1,0]
        self.assertEqual(self.check()['status'],'DISAGREES')

    def test_other_market_type_not_scored(self):
        self.market['sportsMarketType']='spreads'
        self.assertEqual(self.check()['reason'],'NOT_FULL_GAME_MONEYLINE')

    def test_first_half_market_not_treated_as_full_game(self):
        self.market['question']='Raptors vs. 76ers: First Half'
        self.assertEqual(self.check()['reason'],'NOT_FULL_GAME_MONEYLINE')

    def test_wrong_team_labels_block_audit(self):
        self.market['outcomes']=['Yes','No']
        self.assertEqual(self.check()['status'],'REVIEW')


if __name__=='__main__':unittest.main()
