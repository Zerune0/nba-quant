import unittest
from decimal import Decimal as D

from nba_games import parse_time
from nba_q2_delta_audit import mirror,replay


def row(kind,second,ordinal,**fields):
    t=parse_time(f'2026-11-05T00:00:{second:02d}Z')
    base=dict(event_type=kind,received=t,timestamp=t,file='book.parquet',row_ordinal=ordinal,
              asset_id=b'home',mirror_dropped=False,bids=[],asks=[],price=None,side=None,
              best_bid=None,best_ask=None)
    return {**base,**fields}


class ReplayTests(unittest.TestCase):
    def test_price_change_removes_level_and_agrees_with_native_top(self):
        initial=row('book',0,1,bids=[dict(price=D('.4'),size=D(6)),dict(price=D('.3'),size=D(4))],
                    asks=[dict(price=D('.6'),size=D(6))])
        event=row('price_change',2,2,side='BUY',price=D('.4'),size=D(0),best_bid=D('.3'),best_ask=D('.6'))
        result=replay([initial,event],b'home',dict(file='book.parquet',ordinal=1),
                      parse_time('2026-11-05T00:00:01Z'),parse_time('2026-11-05T00:00:06Z'))
        self.assertEqual(result['post_arrival']['top'],['0.3','0.6'])
        self.assertEqual(result['post_arrival']['levels']['BUY'],[['0.3','4']])
        event['best_bid']=D('.4')
        bad=replay([initial,event],b'home',dict(file='book.parquet',ordinal=1),
                   parse_time('2026-11-05T00:00:01Z'),parse_time('2026-11-05T00:00:06Z'))
        self.assertIsNone(bad['post_arrival'])

    def test_mirror_preserves_size_and_reverses_depth(self):
        event=row('price_change',3,3,side='BUY',price=D('.4'),size=D(12),best_bid=D('.4'),
                  best_ask=D('.7'),sequence=40)
        rebuilt=mirror(event,b'away',dict(twin_recv_delta_ns=2_000_000,twin_seq_delta=3))
        self.assertEqual((rebuilt['side'],rebuilt['price'],rebuilt['size']),('SELL',D('.6'),D(12)))
        self.assertEqual((rebuilt['best_bid'],rebuilt['best_ask']),(D('.3'),D('.6')))
        self.assertEqual(rebuilt['sequence'],43)
        self.assertEqual(rebuilt['received'].isoformat(),'2026-11-05T00:00:03.002000+00:00')
