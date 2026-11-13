import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from nba_status import status_snapshot, render
from nba_forward import append, locked


class StatusTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.now=datetime(2026,11,13,19,tzinfo=timezone.utc)

    def tearDown(self):self.temp.cleanup()

    def freeze(self):
        prediction=dict(source_game_id='g',market_id='m',event_slug='nba-tor-phi-2026-11-13',
                        team='PHI',home_team='PHI',away_team='TOR',game_start_utc='2026-11-14T00:00:00Z',
                        probability=.6,shadow_probability=.55,ask=.61,lead_seconds=18000,
                        displayed_market_probability=.59,model_id='synthetic-test',quote_observed_at_utc=self.now.isoformat())
        directory=self.root/'forward'
        with locked(directory):
            return append(directory,'freeze',dict(eligible_for_primary=True,forecasts=[prediction],shadow=None,
                                          recorded_at_utc=self.now.isoformat(),provenance={'code_sha256':{}}))

    def test_missing_data_has_no_invented_metrics_or_records(self):
        status=status_snapshot(self.root,self.now)
        self.assertEqual(status['score']['qualified_frozen_games'],0)
        self.assertFalse((self.root/'forward').exists())
        self.assertIn('尚无已结束并核对',render(status))

    def test_scheduled_time_passed_does_not_imply_result(self):
        self.freeze()
        status=status_snapshot(self.root,self.now)
        self.assertEqual(status['forecasts'][0]['state'],'未到计划开赛')
        status=status_snapshot(self.root,datetime(2026,11,14,2,tzinfo=timezone.utc))
        self.assertEqual(status['forecasts'][0]['state'],'等待赛果核对')
        self.assertEqual(status['score']['qualified_scored_games'],0)

    def test_orphan_record_stops_display(self):
        directory=self.root/'forward';directory.mkdir()
        (directory/'00000001_freeze.json').write_text('{}')
        with self.assertRaises(ValueError):status_snapshot(self.root,self.now)

    def test_scored_result_uses_same_verified_snapshot(self):
        entry=self.freeze();directory=self.root/'forward'
        with locked(directory):
            append(directory,'result',dict(outcomes=[dict(freeze_payload_sha256=entry['payload_sha256'],
                                                         source_game_id='g',outcome_0_won=1)]))
        status=status_snapshot(self.root,self.now)
        self.assertEqual(status['score']['qualified_scored_games'],1)
        self.assertEqual(status['forecasts'][0]['state'],'已核对比分')
        self.assertIn('命中率 100.0%',render(status))
        self.assertEqual(status['score']['evidence_status'],'INSUFFICIENT_SAMPLE')

    def test_html_escapes_external_labels_and_blocks_network(self):
        self.freeze();status=status_snapshot(self.root,self.now)
        status['forecasts'][0]['away_team']='<script>alert(1)</script>'
        page=render(status)
        self.assertNotIn('<script>',page)
        self.assertIn('&lt;script&gt;',page)
        self.assertIn("default-src 'none'",page)
        self.assertIn('冻结时的历史公开报价',page)


if __name__=='__main__':unittest.main()
