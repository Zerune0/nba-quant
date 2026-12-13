import unittest
from datetime import timedelta

from nba_period_coverage import book_evidence


class PeriodCoverageTests(unittest.TestCase):
    def test_arrival_requires_new_post_arrival_book_on_signal_side(self):
        def book(token, received, source=None, valid=True):
            return dict(token=token,at=f'2026-11-03T02:01:{received:02d}+00:00',
                        source_at=f'2026-11-03T02:01:{source if source is not None else received:02d}+00:00',
                        valid=valid,file='archive.parquet',ordinal=received)

        checkpoint = dict(period=2,source_at='2026-11-03T02:01:00Z',
                          next_period_source_at='2026-11-03T02:03:00Z')
        durations = tuple(map(lambda s:timedelta(seconds=s),(5,15,1,12)))
        result = book_evidence(checkpoint,[book('home',4),book('away',7),book('home',8,5),book('home',9)],
                               *durations,'2026-11-03T04:00:00Z')
        self.assertEqual([r['ordinal'] for r in result['signal_books']],[4])
        self.assertEqual([r['ordinal'] for r in result['arrival_books_same_side']],[9])

        invalid = book_evidence(checkpoint,[book('home',3),book('home',4,valid=False),book('home',6)],
                                *durations,'2026-11-03T04:00:00Z')
        self.assertFalse(invalid['signal_books'])
        self.assertFalse(invalid['arrival_books_same_side'])
