import unittest
from polymates_account_check import ReadOnlyClient, NoRedirect, normalize_key


class AccountCheckTests(unittest.TestCase):
    def client(self, mode='mirror'):
        client = ReadOnlyClient('pm_TEST_ONLY_NOT_A_REAL_KEY')
        responses = [dict(leagues=[dict(id='lg_test')]), dict(mode=mode),
                     dict(quotedIn='yes', source='polymarket', bids=[dict(price=.2, size=10)], asks=[])]
        client.calls = []
        def fake_get(path):
            client.calls.append(path)
            return responses.pop(0)
        client._get = fake_get
        return client

    def test_book_still_cannot_prove_freshness(self):
        client = self.client()
        report = client.check('lg_test', '123')
        self.assertEqual(report['upstream_freshness'], 'UNVERIFIABLE')
        self.assertEqual(report['orders_submitted'], 0)
        self.assertNotIn('pm_TEST', str(report))
        self.assertEqual(client.calls[-1], '/api/markets/123/book?league=lg_test')

    def test_exchange_stops_before_book(self):
        client = self.client('exchange')
        with self.assertRaises(RuntimeError):
            client.check('lg_test', '123')
        self.assertEqual(len(client.calls), 2)

    def test_wrong_membership_stops(self):
        client = self.client()
        with self.assertRaises(RuntimeError):
            client.check('lg_other', '123')
        self.assertEqual(len(client.calls), 1)

    def test_rejects_write_route_and_untrusted_url(self):
        client = ReadOnlyClient('pm_TEST_ONLY_NOT_A_REAL_KEY')
        for path in ('/api/leagues/lg_test/orders', 'https://example.com', '/api/me?token=abc'):
            with self.assertRaises(ValueError):
                client._get(path)

    def test_identifiers_cannot_inject_query_or_path(self):
        client = self.client()
        with self.assertRaises(ValueError):
            client.check('lg_test&token=oops', '123')
        self.assertEqual(client.calls, [])

    def test_copy_whitespace_and_header_wrapper(self):
        key = 'pm_TEST_ONLY_NOT_A_REAL_KEY'
        self.assertEqual(normalize_key(' \u00a0' + key + '\n'), key)
        self.assertEqual(normalize_key('Bearer "' + key + '"'), key)

    def test_empty_masked_or_wrong_input_does_not_echo(self):
        for value in ('', '  ', 'nba-quant-local', 'pm_abc...', 'pm_bad secret'):
            with self.assertRaises(ValueError) as result:
                normalize_key(value)
            if value.strip():
                self.assertNotIn(value, str(result.exception))

    def test_redirect_is_not_followed(self):
        self.assertIsNone(NoRedirect().redirect_request(None, None, 302, '', {}, 'https://example.com'))


if __name__ == '__main__':
    unittest.main()
