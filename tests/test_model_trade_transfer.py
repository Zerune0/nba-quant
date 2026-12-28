import unittest
from collections import deque
from decimal import Decimal as D
from nba_model_trade_transfer import exposure
from nba_model_trade_selection import utility

class TradeTransferTests(unittest.TestCase):
    def test_exposure_signed_and_normalized(self):
        g={'home':'H','away':'A'}
        weights=exposure(g,{'H':deque([{1:30,2:10}]),'A':deque([{3:20,4:20}])})
        self.assertAlmostEqual(weights['1']+weights['2'],5)
        self.assertAlmostEqual(weights['3']+weights['4'],-5)
        self.assertNotIn('5',weights)

    def test_insufficient_fills_cannot_win(self):
        a={'fills':1,'net_profit':'100','max_realized_drawdown':'0'}
        self.assertFalse(utility(a,a).is_finite())
        a['fills']=2;a['max_realized_drawdown']='0.01'
        self.assertEqual(utility(a,a),D(90))
