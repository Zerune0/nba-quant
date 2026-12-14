import json
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


class OfflinePortfolioTests(unittest.TestCase):
    def test_restart_preserves_partial_fills_risk_and_cash(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)
            command=[sys.executable,str(ROOT/'nba_offline_portfolio.py'),'--out',tmp]
            first=json.loads(subprocess.check_output(command,text=True))
            second=json.loads(subprocess.check_output(command,text=True))
            self.assertEqual((first['status'],second['status']),('committed','already_committed'))
            self.assertEqual(first['run_id'],second['run_id'])
            self.assertEqual(first['ledger_rows'],12)
            with sqlite3.connect(path/'ledger.sqlite3') as database:
                self.assertEqual(database.execute('SELECT COUNT(*) FROM runs').fetchone(),(1,))
                self.assertEqual(database.execute('SELECT COUNT(*) FROM ledger').fetchone(),(12,))
            report=json.loads((path/(first['run_id']+'.json')).read_bytes())
            self.assertEqual(report['reconciliation']['ending_cash'],'1001.53769512200000')
            self.assertEqual(report['gate_decisions']['E:10:checkpoint:']['reason'],'asynchronous_sides')
            portfolio=report['portfolio']
            self.assertEqual(portfolio['max_capital_committed'],'30')
            self.assertEqual(portfolio['counts']['partial_orders'],2)
            self.assertEqual(portfolio['counts']['sell_fills'],1)
            self.assertTrue(any(r.get('reason')=='risk_cap' for r in portfolio['journal']))
            self.assertEqual(report['orders_submitted'],0)
