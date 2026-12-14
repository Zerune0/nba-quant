import unittest
from decimal import Decimal
from pathlib import Path

from nba_executable_entry_candidate import evaluate_fixture,read

FIXTURE=Path(__file__).resolve().parents[1]/'experiments/period-entry-exit-ablation/executable-entry-fixture.json'


class EntryReplayTests(unittest.TestCase):
    def test_real_fixture_rejects_asynchronous_quotes_and_settles_one_entry(self):
        original=evaluate_fixture(read(FIXTURE))
        self.assertEqual(original['score_time_q1']['fills'],0)
        all_periods=original['score_time_all']
        self.assertEqual(all_periods['checkpoint_decisions']['401909286:q1']['reason'],'asynchronous_sides')
        self.assertEqual((all_periods['fills'],all_periods['filled_winners']),(1,1))
        self.assertEqual(Decimal(all_periods['net_profit']),Decimal('18.47218267264260'))

    def test_worse_arrival_ask_invalidates_previously_valid_signal(self):
        fixture=read(FIXTURE)
        report=evaluate_fixture(fixture)['score_time_all']
        fill,=[r for r in report['journal'] if r['kind']=='fill']
        arrival,=[e for e in fixture['events'] if e['id']==fill['book_id']]
        arrival['asks']=[['0.95','10000']]
        result=evaluate_fixture(fixture)['score_time_all']
        self.assertEqual((result['signals'],result['fills']),(1,0))
        self.assertEqual(Decimal(result['net_profit']),0)
