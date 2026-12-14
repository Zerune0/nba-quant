import unittest
from decimal import Decimal as D

from nba_games import parse_time
from nba_q2_delta_audit import blind_check,mirror,replay


def row(kind,second,ordinal,**fields):
    t=parse_time(f'2026-11-05T00:00:{second:02d}Z')
    base=dict(event_type=kind,received=t,timestamp=t,file='book.parquet',row_ordinal=ordinal,
              asset_id=b'home',mirror_dropped=False,bids=[],asks=[],price=None,side=None,
              best_bid=None,best_ask=None)
    return {**base,**fields}


class ReplayTests(unittest.TestCase):
    def test_same_millisecond_seed_updates_require_recorder_proof(self):
        initial=row('book',0,1,source_witness='A',sequence=9,
                    bids=[dict(price=D('.4'),size=D(6))],asks=[dict(price=D('.6'),size=D(6))])
        newer=row('price_change',0,2,source_witness='A',sequence=10,side='BUY',
                  price=D('.4'),size=D(9),best_bid=D('.4'),best_ask=D('.6'))
        seed=dict(file='book.parquet',ordinal=1)
        start=parse_time('2026-11-05T00:00:01Z')
        end=parse_time('2026-11-05T00:00:06Z')
        proven=replay([newer,initial],b'home',seed,start,end,optimize=True)
        self.assertEqual(proven['terminal_levels']['BUY'],[['0.4','9']])
        self.assertEqual(proven['terminal_updates'],1)
        newer['source_witness']='B'
        ambiguous=replay([newer,initial],b'home',seed,start,end,optimize=True)
        self.assertIsNone(ambiguous['terminal_levels'])
        self.assertEqual(ambiguous['issues'],{'same_millisecond_seed_order_unknown':1})

    def test_blind_check_does_not_copy_reference_depth(self):
        token=(10).to_bytes(32,'big')
        initial=row('book',0,1,asset_id=token,bids=[dict(price=D('.4'),size=D(6))],
                    asks=[dict(price=D('.6'),size=D(6))])
        update=row('price_change',2,2,asset_id=token,side='BUY',price=D('.4'),size=D(9),
                   best_bid=D('.4'),best_ask=D('.6'))
        reference=row('book',3,3,asset_id=token,bids=[dict(price=D('.4'),size=D(11))],
                      asks=[dict(price=D('.6'),size=D(6))])
        seed=dict(file='book.parquet',ordinal=1)
        target=dict(file='book.parquet',ordinal=3,token='10')
        result=blind_check([initial,update,reference],seed,target,optimize=True)
        self.assertEqual(result['status'],'depth_mismatch')
        self.assertEqual(result['differing_levels'],1)
        self.assertTrue(result['same_top'])
        self.assertFalse(result['same_top_sizes'])
        reference['bids'][0]['size']=D(9)
        self.assertEqual(blind_check([initial,update,reference],seed,target,optimize=True)['status'],'depth_exact')

    def test_same_millisecond_snapshot_resets_before_later_delta(self):
        initial=row('book',0,1,bids=[dict(price=D('.4'),size=D(6))],asks=[dict(price=D('.6'),size=D(6))])
        reset=row('book',2,3,sequence=20,source_witness='A',
                  bids=[dict(price=D('.4'),size=D(8))],asks=[dict(price=D('.6'),size=D(6))])
        delta=row('price_change',2,2,sequence=21,source_witness='A',side='BUY',
                  price=D('.4'),size=D(12),best_bid=D('.4'),best_ask=D('.6'))
        seed=dict(file='book.parquet',ordinal=1)
        start=parse_time('2026-11-05T00:00:01Z')
        end=parse_time('2026-11-05T00:00:06Z')
        baseline=replay([initial,delta,reset],b'home',seed,start,end)
        proven=replay([initial,delta,reset],b'home',seed,start,end,optimize=True)
        self.assertIsNone(baseline['post_arrival'])
        self.assertEqual(proven['post_arrival']['levels']['BUY'],[['0.4','12']])
        self.assertEqual(proven['post_arrival']['seed']['ordinal'],3)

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
