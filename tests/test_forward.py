import csv
import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from nba_forward import freeze_run, verified, reconcile, score_ledger, anchor_ledger, verify_anchor, digest, encoded
import hashlib


class ForwardTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.run=self.root/'run';self.ledger=self.root/'ledger'
        (self.run/'quotes').mkdir(parents=True)
        self.now=datetime(2026,11,13,16,tzinfo=timezone.utc)
        self.pred=dict(market_id='m1',event_slug='nba-tor-phi-2026-11-13',source_game_id='g1',team='PHI',
                       home_team='TOR',away_team='PHI',model_id='test-only',probability=.3,
                       game_start_utc='2026-11-14T00:00:00Z',generated_at_utc='2026-11-13T15:59:01Z',data_cutoff_utc='2026-11-13T15:58:00Z')
        self.report=dict(created_at_utc='2026-11-13T15:59:03Z',source='sportsdataverse_espn',
                         independent_data_sha256='synthetic',results=[dict(market_id='m1',reason='INFORMATIONAL_ONLY')])
        self.provenance=lambda:dict(git_commit='test-only',working_tree_clean=True,
                                   code_sha256={'nba_forecast.py':'test-only','nba_elo_baseline.py':'test-only'})
        self.write_run()

    def tearDown(self): self.temp.cleanup()

    def write_run(self):
        raw=b'{"synthetic_test_input":true}'
        (self.run/'independent_games.json').write_bytes(raw)
        self.report.update(independent_data_file='independent_games.json',independent_data_sha256=hashlib.sha256(raw).hexdigest())
        (self.run/'predictions.json').write_text(json.dumps([self.pred]))
        row=dict(market_id='m1',outcome_0_team='PHI',outcome_0_price='.31',outcome_0_ask='.32',fetched_at_utc='2026-11-13T15:59:02Z')
        with (self.run/'quotes'/'nba_moneyline_test.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(row));writer.writeheader();writer.writerow(row)

        for name, value in [('discovery_rows.json', [row]), ('quote_rows.json', [row]), ('schedule_checks.json', [])]:
            (self.run/name).write_text(json.dumps(value))
        names = ('independent_games.json','predictions.json','discovery_rows.json','quote_rows.json','schedule_checks.json')
        self.report['artifacts_sha256'] = {name:hashlib.sha256((self.run/name).read_bytes()).hexdigest() for name in names}
        (self.run/'report.json').write_text(json.dumps(self.report))

    def test_missing_or_tampered_retained_quotes_block_freeze(self):
        (self.run/'quote_rows.json').write_text('[]')
        with self.assertRaisesRegex(ValueError, 'changed'):
            self.freeze()
        self.write_run()
        del self.report['artifacts_sha256']['quote_rows.json']
        (self.run/'report.json').write_text(json.dumps(self.report))
        with self.assertRaisesRegex(ValueError, 'manifest'):
            self.freeze()

    def freeze(self,**kwargs):
        return freeze_run(self.run,self.ledger,now=self.now,provenance_fn=self.provenance,**kwargs)

    def result_file(self,**extra):
        game=dict(game_id='g1',home='TOR',away='PHI',start_utc='2026-11-14T00:00:00Z',status='final',
                  home_score=100,away_score=110,fetched_at_utc='2026-11-14T04:00:00Z')
        game.update(extra)
        path=self.root/'games.json';path.write_text(json.dumps(dict(source='sportsdataverse_espn',pagination_complete=True,games=[game])))
        return path

    def test_freeze_and_duplicate_game_policy(self):
        self.assertEqual(self.freeze()['recorded'],1)
        self.assertEqual(self.freeze()['recorded'],0)
        self.assertEqual(len(verified(self.ledger)),1)
        self.assertEqual(score_ledger(self.ledger)['pending_games'],1)

    def test_payload_tampering_detected(self):
        self.freeze()
        (self.ledger/'00000001_freeze.json').write_text('{}')
        with self.assertRaises(ValueError): verified(self.ledger)

    def test_truncated_index_detected(self):
        self.freeze()
        (self.ledger/'journal.jsonl').write_text('')
        with self.assertRaises(ValueError): verified(self.ledger)

    def test_hash_anchor_contains_no_probability_or_quote(self):
        self.freeze()
        path=self.root/'anchor.json'
        anchor_ledger(self.ledger,path)
        value=json.loads(path.read_text())
        self.assertEqual(value['freezes'][0]['games'],1)
        self.assertNotIn('probability',path.read_text())
        self.assertNotIn('ask',path.read_text())
        with self.assertRaises(FileExistsError): anchor_ledger(self.ledger,path)

    def test_anchor_accepts_later_result_append(self):
        self.freeze();path=self.root/'anchor.json';anchor_ledger(self.ledger,path)
        reconcile(self.result_file(),self.ledger,self.now+timedelta(days=1))
        records=verified(self.ledger)
        self.assertEqual(len(records),2)
        self.assertEqual(verify_anchor(records,path)['anchored_games'],1)

    def test_recomputed_local_chain_still_differs_from_prior_anchor(self):
        self.freeze();path=self.root/'anchor.json';anchor_ledger(self.ledger,path)
        payload_path=self.ledger/'00000001_freeze.json'
        payload=json.loads(payload_path.read_text());payload['forecasts'][0]['probability']=.9
        raw=encoded(payload);payload_path.write_bytes(raw)
        index=self.ledger/'journal.jsonl';entry=json.loads(index.read_text())
        del entry['entry_sha256'];entry['payload_sha256']=hashlib.sha256(raw).hexdigest()
        entry['entry_sha256']=digest(entry);index.write_bytes(encoded(entry)+b'\n')
        records=verified(self.ledger)  # A local hash chain alone is intentionally not tamperproof.
        with self.assertRaises(ValueError):verify_anchor(records,path)

    def test_anchor_does_not_allow_missing_original_record(self):
        self.freeze();path=self.root/'anchor.json';anchor_ledger(self.ledger,path)
        with self.assertRaises(ValueError):verify_anchor([],path)

    def test_final_snapshot_cannot_predate_game(self):
        self.freeze()
        result=reconcile(self.result_file(fetched_at_utc='2026-11-13T15:00:00Z'),self.ledger,self.now+timedelta(days=1))
        self.assertEqual(result['new_results'],0)
        self.assertEqual(result['pending'][0]['reason'],'RESULT_SNAPSHOT_PREDATES_GAME')

    def test_source_asset_cannot_have_future_update_time(self):
        self.freeze()
        result=reconcile(self.result_file(source_updated_at_utc='2026-11-16T00:00:00Z'),self.ledger,self.now+timedelta(days=1))
        self.assertEqual(result['new_results'],0)
        self.assertEqual(result['pending'][0]['reason'],'RESULT_ASSET_IN_FUTURE')

    def test_old_run_cannot_be_backfilled(self):
        self.report['created_at_utc']='2026-11-12T15:59:03Z';self.write_run()
        with self.assertRaises(ValueError): self.freeze()

    def test_fresh_report_cannot_extend_prediction_age(self):
        self.pred['generated_at_utc']='2026-11-13T15:50:00Z'
        self.pred['data_cutoff_utc']='2026-11-13T15:49:00Z';self.write_run()
        result=self.freeze()
        self.assertEqual(result['recorded'],0)
        self.assertEqual(result['skipped'][0]['reason'],'MODEL_OBSERVATION_TOO_OLD')

    def test_poststart_prediction_not_recorded(self):
        self.pred['game_start_utc']='2026-11-13T15:00:00Z';self.write_run()
        self.assertEqual(self.freeze()['recorded'],0)

    def test_result_reconciliation_and_deduplication(self):
        self.freeze();path=self.result_file();now=self.now+timedelta(days=1)
        self.assertEqual(reconcile(path,self.ledger,now)['new_results'],1)
        self.assertEqual(reconcile(path,self.ledger,now)['new_results'],0)
        score=score_ledger(self.ledger)
        self.assertEqual(score['qualified_scored_games'],1)
        self.assertEqual(score['evidence_status'],'INSUFFICIENT_SAMPLE')
        self.assertFalse(score['market_settlement_or_profit_verified'])
        model=next(iter(score['model_versions'].values()))
        self.assertAlmostEqual(model['raw_model']['brier'],.49)

    def test_rescheduled_and_not_final_are_pending(self):
        self.freeze();now=self.now+timedelta(days=1)
        r=reconcile(self.result_file(status='in_progress'),self.ledger,now)
        self.assertEqual(r['new_results'],0)
        r=reconcile(self.result_file(start_utc='2026-11-14T02:00:00Z'),self.ledger,now)
        self.assertEqual(r['pending'][0]['reason'],'RESCHEDULED_REVIEW_REQUIRED')

    def test_shadow_maps_home_probability_before_flipping(self):
        path=self.root/'calibration.json'
        path.write_text(json.dumps(dict(parameters=dict(intercept=-.35,slope=1,ridge=.001,converged=True),
                                        calibration_end='2025-06-22',calibration_season=2025)))
        self.freeze(shadow_path=path)
        p=verified(self.ledger)[0]['payload']['forecasts'][0]
        self.assertGreater(p['shadow_probability'],p['probability'])

    def test_dirty_code_not_primary(self):
        self.provenance=lambda:dict(git_commit='test',working_tree_clean=False,code_sha256={})
        self.assertFalse(self.freeze()['eligible_for_primary'])
        self.assertEqual(score_ledger(self.ledger)['qualified_frozen_games'],0)


if __name__=='__main__': unittest.main()
