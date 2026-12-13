import tempfile
import unittest
from decimal import Decimal as D
from pathlib import Path

from nba_event_execution import append, decision
from nba_games import parse_time


class ExecutionAcceptanceTests(unittest.TestCase):
    def test_partial_fill_requires_post_arrival_book(self):
        at='2026-12-12T03:00:00+00:00'
        event={'at':at,'p_home':'.9'}
        market={'tokens':{'home':'h','away':'a'},'closed':'2026-12-12T04:00:00+00:00'}
        spec=dict(execution_delay_seconds=1,book_max_age_seconds=15,
                  execution_snapshot_wait_seconds=10,minimum_net_edge='.03',
                  fee_rate_scenario='.05',max_cash_per_signal='10')
        def book(second, qty):
            stamp=parse_time(f'2026-12-12T03:00:{second:02d}+00:00')
            return dict(received=stamp,event=stamp,bid=D('.4'),asks=[(D('.5'),D(qty))],file='test',ordinal=second)
        self.assertEqual(decision(event,market,{'h':[book(0,100)]},spec)['reason'],
                         'no_execution_book_in_window')
        row=decision(event,market,{'h':[book(0,100),book(2,1)]},spec)
        self.assertEqual(D(row['shares']),1)
        self.assertEqual(D(row['fee']),D('.0125'))
        self.assertEqual(row['execution_status'],'partial_or_lot_residual')

    def test_restarted_ledger_checks_identity_and_payload(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'state.sqlite3'
            self.assertTrue(append(path,'frozen','trade',{'cost':'10'}))
            self.assertFalse(append(path,'frozen','trade',{'cost':'10'}))
            with self.assertRaises(ValueError):
                append(path,'frozen','trade',{'cost':'11'})
