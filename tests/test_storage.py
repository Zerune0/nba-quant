import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch
from bdl_data import write_json


class StorageTests(unittest.TestCase):
    def test_concurrent_publishers_leave_one_complete_document(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'snapshot.json'
            values=[{'writer':i,'rows':[i]*300} for i in range(30)]
            with ThreadPoolExecutor(max_workers=8) as pool:
                list(pool.map(lambda value:write_json(path,value),values))
            result=json.loads(path.read_text())
            self.assertIn(result,values)
            self.assertEqual(list(Path(directory).glob('*.tmp')),[])

    def test_failed_replace_preserves_prior_document_and_cleans_temp(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'snapshot.json';write_json(path,{'version':1})
            with patch('bdl_data.os.replace',side_effect=OSError('simulated interruption')):
                with self.assertRaises(OSError):write_json(path,{'version':2})
            self.assertEqual(json.loads(path.read_text()),{'version':1})
            self.assertEqual(len(list(Path(directory).iterdir())),1)

    def test_nonfinite_result_cannot_replace_prior_document(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'snapshot.json';write_json(path,{'valid':True})
            with self.assertRaises(ValueError):write_json(path,{'probability':float('nan')})
            self.assertEqual(json.loads(path.read_text()),{'valid':True})
