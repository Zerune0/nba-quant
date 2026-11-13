"""Entire offline lifecycle with synthetic games; no real prediction evidence or HTTP."""
import csv
import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from bdl_data import write_json
from run_nba import run
from nba_forward import freeze_run, reconcile, score_ledger, verified
from nba_status import status_snapshot, render


class LifecycleTests(unittest.TestCase):
    def test_run_freeze_pending_result_duplicate_and_display(self):
        now=datetime(2026,11,13,18,tzinfo=timezone.utc)
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);source=root/'sdv/games.json';ledger=root/'forward'
            history=[]
            for i in range(20):
                day=(now.date()-timedelta(days=20-i)).isoformat()
                history.append(dict(game_id=f'h{i}',date=day,season=2027,home='TOR',away='PHI',
                                    start_utc=day+'T23:00:00Z',status='final',neutral=False,
                                    home_score=110 if i%2 else 90,away_score=100,
                                    fetched_at_utc=(now-timedelta(minutes=1)).isoformat()))
            game=dict(game_id='future',date='2026-11-13',season=2027,home='TOR',away='PHI',
                      start_utc='2026-11-14T00:00:00Z',status='scheduled',neutral=False,
                      home_score=None,away_score=None,fetched_at_utc=(now-timedelta(minutes=1)).isoformat())
            dataset=dict(source='sportsdataverse_espn',pagination_complete=True,
                         completed_at_utc=(now-timedelta(minutes=1)).isoformat(),games=history+[game])
            write_json(source,dataset)
            clocks=iter([now,now+timedelta(seconds=1),now+timedelta(seconds=3)])
            calls=[]
            def fake_public_snapshot(output):
                calls.append(output);output.mkdir(parents=True)
                row=dict(market_id='123',event_slug='nba-tor-phi-2026-11-13',game='Synthetic TOR vs PHI',
                         outcome_0_team='TOR',outcome_1_team='PHI',identity_status='PASS',quote_status='PASS',
                         game_start_utc=game['start_utc'],outcome_0_ask='.56',outcome_0_price='.55',live=False,
                         fetched_at_utc=(now+timedelta(seconds=len(calls))).isoformat())
                with (output/'nba_moneyline_test.csv').open('w',newline='') as handle:
                    writer=csv.DictWriter(handle,fieldnames=list(row));writer.writeheader();writer.writerow(row)
                return {'rows':[row]}
            run_dir,report=run(source,root/'runs',fetch=fake_public_snapshot,clock=lambda:next(clocks))
            self.assertEqual(report['results'][0]['reason'],'INFORMATIONAL_ONLY')
            provenance=lambda:dict(git_commit='SYNTHETIC_TEST_ONLY',working_tree_clean=True,code_sha256={})
            receipt=freeze_run(run_dir,ledger,now=now+timedelta(seconds=4),provenance_fn=provenance)
            self.assertTrue(receipt['eligible_for_primary']);self.assertEqual(receipt['recorded'],1)
            self.assertEqual(freeze_run(run_dir,ledger,now=now+timedelta(seconds=5),provenance_fn=provenance)['recorded'],0)
            pending=reconcile(source,ledger,now+timedelta(seconds=6))
            self.assertEqual(pending['new_results'],0)
            self.assertEqual(pending['pending'][0]['reason'],'INDEPENDENT_GAME_NOT_FINAL')
            predictions=json.loads((run_dir/'predictions.json').read_text())
            game.update(status='final',home_score=80,away_score=100,
                        fetched_at_utc='2026-11-14T04:00:00Z',source_updated_at_utc='2026-11-14T03:59:00Z')
            write_json(source,dataset);after=datetime(2026,11,14,5,tzinfo=timezone.utc)
            self.assertEqual(reconcile(source,ledger,after)['new_results'],1)
            self.assertEqual(reconcile(source,ledger,after)['new_results'],0)
            score=score_ledger(ledger)
            self.assertEqual(score['qualified_scored_games'],1);self.assertEqual(score['pending_games'],0)
            raw=next(iter(score['model_versions'].values()))['raw_model']
            self.assertAlmostEqual(raw['brier'],predictions[0]['probability']**2)
            self.assertFalse(score['market_settlement_or_profit_verified'])
            self.assertEqual(score['orders_submitted'],0)
            self.assertEqual(len(verified(ledger)),2)
            status=status_snapshot(root,after)
            self.assertEqual(status['forecasts'][0]['outcome_0_won'],0)
            self.assertIn('已核对比分',render(status))
            self.assertEqual(status['score'],score)
