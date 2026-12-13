import json
import unittest
from decimal import Decimal as D
from pathlib import Path

from nba_portfolio_forward import run


class PortfolioTests(unittest.TestCase):
    def test_partial_exit_and_residual_settlement(self):
        spec=json.loads((Path(__file__).resolve().parents[1]/'experiments/portfolio-forward/protocol.json').read_bytes())
        def event(kind,sec,**payload):
            return dict(kind=kind,id=f'{sec}:{kind}',game_id='g',at=f'2026-12-15T01:00:{sec:02d}Z',**payload)
        def book(sec,bid,ask,size):
            return event('book',sec,source_at=f'2026-12-15T01:00:{sec:02d}Z',token='h',open=True,
                         bids=[[bid,size]],asks=[[ask,size]])
        doc=dict(mode='test_only',planned_games=['g'],evaluated_through='2026-12-15T01:01:00Z',
                 contracts={'g':{'tokens':{'home':'h','away':'a'},'fee_rate':'0.05'}},
                 events=[book(0,'.40','.50','20'),event('checkpoint',1,period=1,p_home='.9'),
                         book(3,'.40','.50','20'),book(5,'.60','.70','4'),
                         event('checkpoint',6,period=2,p_home='.4'),book(8,'.60','.70','4'),
                         event('settlement',10,payout={'h':'1','a':'0'})])
        report=run(doc,spec)
        fills=[r for r in report['journal'] if r['kind']=='fill']
        self.assertEqual([r['side'] for r in fills],['buy','sell'])
        self.assertEqual([D(r['shares']) for r in fills],[5,1])
        self.assertEqual(report['counts']['partial_orders'],2)
        self.assertEqual(D(report['ending_cash']),D('1002.0255'))
        self.assertIsNone(report['net_profit'])
        self.assertEqual(report['pending_positions'],0)
