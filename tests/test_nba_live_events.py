import importlib.util
import json
import tempfile
import unittest
from pathlib import Path


@unittest.skipUnless(all(importlib.util.find_spec(k) for k in ('numpy','pyarrow','scipy')),
                     'research dependencies')
class LiveSnapshotTests(unittest.TestCase):
    def test_live_snapshot_scores_only_current_prefix_and_verifies_hash(self):
        from nba_live_events import URL, evaluate_snapshot, model_files
        from study_sources import digest, record
        root=Path(__file__).resolve().parents[1]
        models=root/'experiments/in-game-v1'
        possession=root/'experiments/in-game-live'
        with tempfile.TemporaryDirectory() as tmp:
            dest=Path(tmp)
            game=dict(id='123',date='2025-01-01T00:00:00Z',
                      competitors=[dict(homeAway='home',id='1',team={'abbreviation':'BOS'}),
                                   dict(homeAway='away',id='2',team={'abbreviation':'NYK'})],
                      status={'type':{'state':'in','completed':False}})
            play=dict(id='1234',period={'number':1},clock={'displayValue':'11:58'},team={'id':'1'},
                      homeScore=2,awayScore=0,type={'text':'Jump Shot'},shootingPlay=True,scoringPlay=True)
            record(dest/'source.json',dict(header=dict(id='123',competitions=[game]),plays=[play]))
            record(dest/'pregame.json',dict(game_id='123',start_utc=game['date'],issued_at='2024-12-31T21:00:00Z',
                                           home='BOS',away='NYK',logistic=.6))
            record(dest/'receipt.json',dict(url=URL+'123',game_id='123',
                requested_at='2025-01-01T00:05:00Z',received_at='2025-01-01T00:05:01Z',
                pregame_home=.6,pregame_sha256=digest((dest/'pregame.json').read_bytes()),
                source_sha256=digest((dest/'source.json').read_bytes()),
                model_sha256={path.name:digest(path.read_bytes()) for path in model_files(models,possession).values()}))
            result=evaluate_snapshot(dest,models,possession)
            self.assertTrue(result['prospective'])
            self.assertEqual(result['score'],(2,0))
            for variants in result['predictions'].values():
                self.assertEqual(len(variants),3)
                for distribution in variants.values():
                    self.assertAlmostEqual(sum(distribution.values()),1.)
            prior=json.loads((dest/'pregame.json').read_bytes())
            (dest/'pregame.json').write_text(json.dumps(dict(prior,logistic=.9)))
            with self.assertRaisesRegex(ValueError,'Pregame|pregame'):
                evaluate_snapshot(dest,models,possession)

    def test_poll_continues_after_rejected_snapshot(self):
        from unittest.mock import patch
        from nba_live_events import poll
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)
            with patch('nba_live_events.capture',side_effect=[ValueError('bad snapshot'),{'final_score':[1,0]}]) as capture:
                poll('123',out,None,None,.5,None,2,0)
            self.assertEqual(capture.call_count,2)
            self.assertEqual(len(list(out.glob('poll-failure-*.json'))),1)
