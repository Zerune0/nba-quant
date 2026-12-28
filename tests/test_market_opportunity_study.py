import unittest
import json
from pathlib import Path
from nba_market_opportunity_study import risk, opportunity, utility

class OpportunityStudyTests(unittest.TestCase):
    def test_risk_counts_zero_trade_games_and_all_costs(self):
        rows=[{'game_id':'a','date':'d1'},{'game_id':'b','date':'d2'}]
        journal=[{'kind':'fill','game_id':'a','side':'buy','gross':'3','fees':'0.2'}, {'kind':'settlement','game_id':'a','shares':'5','payout':'1'}]
        result=risk(journal,rows)
        self.assertAlmostEqual(result['game_profit']['a'],1.8)
        self.assertEqual(result['game_profit']['b'],0)
        self.assertIsNone(result['profit_factor'])
        self.assertEqual(len(result['daily_returns']),2)

    def test_gate_utility_requires_multiple_fills(self):
        r={'fills':1,'net_profit':'20','max_realized_drawdown':'0'}
        self.assertIsNone(utility(r,r))
        r['fills']=2;r['max_realized_drawdown']='0.01'
        self.assertEqual(utility(r,r),10.)

    def test_opportunity_features_do_not_use_future_labels(self):
        row={'p_market':.5,'period':1,'score':[22,20],'predictions':{'logistic':.55,'probit':.56,'player_hierarchy':.52,'gru':.51},'y':1}
        event={'at':'2026-10-28T00:00:03+00:00'}
        book={'bids':[[.49,100]],'asks':[[.51,100]],'source_at':'2026-10-28T00:00:01+00:00'}
        from decimal import Decimal
        a=opportunity(row,event,'home',book,Decimal('.55'),'10',3,'0.05','0.10')
        self.assertEqual(a,opportunity({**row,'y':0},event,'home',book,Decimal('.55'),'10',3,'0.05','0.10'))

    def test_research_gate_blocks_entry_but_preserves_exit(self):
        from nba_offline_portfolio import replay
        root=Path(__file__).resolve().parents[1]
        doc=json.loads((root/'learning/offline_portfolio_fixture.json').read_bytes())
        policy=json.loads((root/'experiments/portfolio-forward/protocol.json').read_bytes())
        for event in doc['events']:
            if event['id'] in ('B:10:checkpoint:','A:20:checkpoint:'):
                event['research_entry_allowed']=False
        normal=replay(doc,policy)
        controlled=replay(doc,{**policy,'research_dynamic_risk':True})
        self.assertNotEqual(normal['gate_decisions']['B:10:checkpoint:']['reason'],'research_opportunity_gate')
        self.assertEqual(controlled['gate_decisions']['B:10:checkpoint:']['reason'],'research_opportunity_gate')
        self.assertTrue(any(r['kind']=='fill' and r['side']=='sell' and r['game_id']=='A' for r in controlled['portfolio']['journal']))
