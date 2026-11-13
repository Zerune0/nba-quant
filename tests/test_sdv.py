import csv
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from sdv_data import API, ROOT, collect, normalize_sdv


def row(**extra):
    result = dict(game_id='abc', season='2027', season_type='2', date='2026-11-13T00:00Z',
                  home_abbreviation='WSH', away_abbreviation='NY', neutral_site='false',
                  status_type_name='STATUS_SCHEDULED', status_type_state='pre', status_type_completed='false',
                  time_valid='true', home_score='0', away_score='0')
    result.update(extra)
    return result


class SDVTests(unittest.TestCase):
    def test_aliases_home_and_new_york_date(self):
        g = normalize_sdv(row(), 2027, '2026-11-12T16:00Z', '2026-11-12T12:00Z')
        self.assertEqual((g['home'], g['away'], g['date']), ('WAS', 'NYK', '2026-11-12'))
        self.assertFalse(g['neutral'])
        self.assertEqual(g['season'], 2027)

    def test_final_requires_completed_status(self):
        g = normalize_sdv(row(status_type_name='STATUS_FINAL', status_type_completed='true',
                              home_score='100.0', away_score='90'), 2027, '2026-11-12T16:00Z', '2026-11-12T12:00Z')
        self.assertEqual(g['status'], 'final')
        self.assertEqual(g['home_score'], 100)

    def test_winner_flag_conflict_blocks_ingestion(self):
        with self.assertRaisesRegex(ValueError,'WINNER_FLAG_SCORE_CONFLICT'):
            normalize_sdv(row(status_type_name='STATUS_FINAL',status_type_completed='true',
                              home_score='110',away_score='100',home_winner='false'),2027,'','')

    def test_tbd_teams_not_guessed(self):
        with self.assertRaises(ValueError):
            normalize_sdv(row(home_abbreviation='TBD'), 2027, '', '')

    def test_all_star_game_excluded_explicitly(self):
        with self.assertRaisesRegex(ValueError, 'ALL_STAR_EXCLUDED'):
            normalize_sdv(row(home_abbreviation='EAST', away_abbreviation='WEST'), 2027, '', '')

    def test_unknown_named_team_is_not_silently_excluded(self):
        with self.assertRaisesRegex(ValueError, 'UNRECOGNIZED_TEAM'):
            normalize_sdv(row(home_abbreviation='WRONG'), 2027, '', '')

    def test_hash_verified_public_collection(self):
        handle = io.StringIO()
        writer = csv.DictWriter(handle, fieldnames=list(row()))
        writer.writeheader()
        writer.writerow(row())
        data = handle.getvalue().encode()
        metadata = {'assets': [dict(name='nba_schedule_2027.csv', browser_download_url=ROOT + 'nba_schedule_2027.csv',
                                    digest='sha256:' + hashlib.sha256(data).hexdigest(), size=len(data),
                                    updated_at='2026-11-12T12:00:00Z')]}
        def read(url, **kwargs):
            return json.dumps(metadata).encode() if url == API else data
        with tempfile.TemporaryDirectory() as d:
            result = collect(2027, 2027, Path(d), reader=read)
            self.assertEqual(result['source'], 'sportsdataverse_espn')
            self.assertEqual(len(result['games']), 1)
            self.assertTrue((Path(d) / 'games.json').exists())

    def test_digest_mismatch_is_not_published(self):
        metadata = {'assets': [dict(name='nba_schedule_2027.csv', browser_download_url=ROOT + 'nba_schedule_2027.csv',
                                    digest='sha256:' + '0'*64, size=3, updated_at='2026-11-12T12:00:00Z')]}
        def read(url, **kwargs): return json.dumps(metadata).encode() if url == API else b'bad'
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError): collect(2027, 2027, Path(d), reader=read)
            self.assertFalse((Path(d) / 'games.json').exists())


if __name__ == '__main__': unittest.main()
