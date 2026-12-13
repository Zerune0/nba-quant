import json
import unittest
from decimal import Decimal as D
from pathlib import Path

from nba_portfolio_forward import run


class PortfolioTests(unittest.TestCase):
    def test_historical_pregame_position_can_exit_without_reentry(self):
        spec = json.loads((Path(__file__).resolve().parents[1]/
                           'experiments/portfolio-forward/protocol.json').read_bytes())

        def event(kind, sec, **payload):
            return dict(kind=kind,id=f'{sec}:{kind}',game_id='g',
                        at=f'2026-12-15T01:00:{sec:02d}Z',**payload)

        def book(sec, source_sec):
            return event('book',sec,source_at=f'2026-12-15T01:00:{source_sec:02d}Z',
                         token='h',open=True,bids=[['.7','100']],asks=[['.8','100']])

        doc = dict(mode='historical_period_replay',planned_games=['g'],
                   evaluated_through='2026-12-15T01:01:00Z',
                   contracts={'g':{'tokens':{'home':'h','away':'a'},'fee_rate':'0'}},
                   events=[event('opening_fill',0,token='h',shares='10',cost='5.5',fees='.1'),
                           book(2,2),event('checkpoint',3,period=1,p_home='.5'),
                           book(4,3),book(5,5),event('checkpoint',6,period=2,p_home='.99'),
                           event('settlement',10,payout={'h':'1','a':'0'})])
        report = run(doc,spec)
        fills = [row for row in report['journal'] if row['kind']=='fill']
        self.assertEqual([(row['side'],row['book_id']) for row in fills],[('sell','5:book')])
        self.assertEqual(report['counts']['orders'],1)
        self.assertEqual(D(report['net_profit']),D('1.5'))
        self.assertEqual(report['pending_positions'],0)
        no_exit = run(doc,{**spec,'allow_intraday_sell':False})
        self.assertEqual(no_exit['counts']['orders'],0)
        self.assertEqual(D(no_exit['net_profit']),D('4.5'))

    def test_market_anchor_can_abstain_from_a_raw_entry(self):
        spec=json.loads((Path(__file__).resolve().parents[1]/
                         'experiments/portfolio-forward/protocol.json').read_bytes())
        at='2026-12-15T01:00:00Z'
        doc=dict(mode='test_only',planned_games=['g'],evaluated_through='2026-12-15T01:01:00Z',
                 contracts={'g':{'tokens':{'home':'h','away':'a'},'fee_rate':'0'}},
                 events=[dict(kind='book',id='book',game_id='g',at=at,source_at=at,
                              token='h',open=True,bids=[['.4','20']],asks=[['.5','20']]),
                         dict(kind='checkpoint',id='signal',game_id='g',period=1,
                              at='2026-12-15T01:00:01Z',p_home='.9')])
        self.assertEqual(run(doc,spec)['counts']['orders'],1)
        self.assertEqual(run(doc,{**spec,'entry_market_weight':'1'})['counts']['orders'],0)
        self.assertEqual(run(doc,{**spec,'allow_intraday_buy':False})['counts']['orders'],0)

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
