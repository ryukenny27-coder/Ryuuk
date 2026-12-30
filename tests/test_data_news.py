import unittest
from unittest.mock import patch
from ryuuk.data import Candle, DemoDataSource, TwelveDataClient, completed_candles
from ryuuk.news import NewsFilter


class DataTests(unittest.TestCase):
    def test_demo_history_is_stable_across_window_sizes_and_minutes(self):
        source = DemoDataSource()
        with patch('ryuuk.data.time.time', return_value=6000):
            short = source.fetch_history('1m', 10)
            long = source.fetch_history('1m', 100)
        self.assertEqual(short, long[-10:])
        with patch('ryuuk.data.time.time', return_value=6060):
            shifted = source.fetch_history('1m', 10)
        self.assertEqual(short[1:], shifted[:-1])

    def test_invalid_and_forming_candles_excluded(self):
        rows = [Candle(60, 1, 2, .5, 1.5, 1), Candle(120, 1, 2, .5, 1.5, 1),
                Candle(61, 1, 2, .5, 1.5, 1), Candle(0, 1, 2, .5, 1.5, 1),
                Candle(60, 1, 2, .5, float('nan'), 1)]
        self.assertEqual([c.ts for c in completed_candles(rows, 60, 125)], [60])

    def test_provider_errors_are_not_silent_empty_history(self):
        with patch('requests.get') as get:
            get.return_value.json.return_value = {'status': 'error', 'message': 'secret'}
            with self.assertRaises(ValueError):
                TwelveDataClient('secret').fetch_history('1m')
            self.assertEqual(get.call_args.kwargs['params']['interval'], '1min')
            self.assertEqual(get.call_args.kwargs['params']['timezone'], 'UTC')

    def test_news_unknown_or_stale_blocks(self):
        source = DemoDataSource()
        news = NewsFilter(source)
        self.assertTrue(news.blocked())
        with patch('ryuuk.news.time.time', return_value=3000):
            news.refresh()
            self.assertFalse(news.blocked())
        self.assertTrue(news.blocked(5000))
        with patch.object(source, 'fetch_calendar', side_effect=ValueError('private-token')):
            news.refresh()
        self.assertFalse(news.available)
        self.assertTrue(news.blocked())
