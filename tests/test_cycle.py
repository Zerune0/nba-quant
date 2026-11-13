import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from nba_cycle import cycle


class CycleTests(unittest.TestCase):
    def test_source_failure_does_not_call_market_or_invent_results(self):
        with tempfile.TemporaryDirectory() as directory:
            data=Path(directory)
            with patch('nba_cycle.run') as market:
                receipt,path=cycle(data,data/'missing.json')
            market.assert_not_called()
            self.assertFalse(receipt['success'])
            self.assertEqual(receipt['orders_submitted'],0)
            self.assertTrue(path.exists())
            self.assertTrue((data/'status.html').exists())
            self.assertEqual(receipt['stages'][1]['status'],'FAILED')

    def test_market_failure_still_publishes_verified_status_and_error_receipt(self):
        with tempfile.TemporaryDirectory() as directory:
            data=Path(directory);games=data/'games.json'
            games.write_text(json.dumps(dict(source='sportsdataverse_espn',pagination_complete=True,games=[])))
            with patch('nba_cycle.run',side_effect=RuntimeError('Synthetic public HTTP failure')):
                receipt,path=cycle(data,games)
            stages={s['name']:s for s in receipt['stages']}
            self.assertEqual(stages['result_reconciliation']['status'],'OK')
            self.assertEqual(stages['pregame_forecasts']['status'],'FAILED')
            self.assertNotIn('pregame_freeze',stages)
            self.assertEqual(stages['local_status']['status'],'OK')
            self.assertEqual(json.loads(path.read_text())['success'],False)

    def test_corrupt_journal_stops_network_and_replacement_status(self):
        with tempfile.TemporaryDirectory() as directory:
            data=Path(directory);ledger=data/'forward';ledger.mkdir()
            (ledger/'00000001_freeze.json').write_text('{}')
            (data/'status.html').write_text('prior snapshot')
            with patch('nba_cycle.run') as market:
                receipt,_=cycle(data,data/'games.json')
            market.assert_not_called()
            self.assertFalse(receipt['success'])
            self.assertEqual((data/'status.html').read_text(),'prior snapshot')
            self.assertTrue(all(s['status']=='FAILED' for s in receipt['stages']))
