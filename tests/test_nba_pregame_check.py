import tempfile
import unittest
from datetime import date, datetime, timezone
from pathlib import Path

from nba_pregame_check import check, verified_book


class ManualPregameCheckTests(unittest.TestCase):
    def test_rejects_stale_or_wrong_token(self):
        observed=datetime(2026,12,14,12,tzinfo=timezone.utc)
        book=dict(market='m',asset_id='home',timestamp=str(int(observed.timestamp()*1000)),
                  bids=[dict(price='.45',size='10')],asks=[dict(price='.46',size='10')])
        self.assertEqual(verified_book(book,'m','home',observed,15)['ask_levels'],1)
        with self.assertRaisesRegex(ValueError,'different'):
            verified_book(book,'m','away',observed,15)
        book['timestamp']=str(int(observed.timestamp()*1000)-16000)
        with self.assertRaisesRegex(ValueError,'freshness'):
            verified_book(book,'m','home',observed,15)

    def test_missing_fixture_leaves_receipt_and_skips_dependent_requests(self):
        calls=[]
        def unavailable(url,limit):
            calls.append(url)
            raise OSError('offline')
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/'receipt'
            result=check(date(2026,12,14),'missing','missing',out,reader=unavailable)
            self.assertFalse(result['source_checks_passed'])
            self.assertFalse(result['counts_for_forward'])
            self.assertEqual(len(calls),1)
            self.assertEqual(result['checks']['contract']['status'],'not_checked')
            self.assertTrue((out/'receipt.json').is_file())
