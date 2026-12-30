from copy import deepcopy
import unittest
from unittest.mock import Mock, patch

import requests

from ryuuk.calendar_feed import CalendarFeedError, WeeklyCalendar, parse_calendar, CALENDAR_URL
from ryuuk.data import TwelveDataClient, parse_ts
from ryuuk.news import NewsFilter

NOW = parse_ts('2026-12-30T12:00:00Z')


def feed():
    return [
        dict(title='EUR release', country='EUR', date='2026-12-30T12:05:00+00:00', impact='High'),
        dict(title='USD release', country='USD', date='2026-12-30T07:08:00-05:00', impact='High'),
        dict(title='GBP release', country='GBP', date='2026-12-30T12:15:00Z', impact='High'),
        dict(title='USD low', country='USD', date='2026-12-30T12:30:00Z', impact='Low'),
        dict(title='USD holiday', country='USD', date='2026-12-31T00:00:00-05:00', impact='Holiday'),
    ]


def response(payload=None, code=200):
    result = Mock(status_code=code, headers={})
    result.json.return_value = feed() if payload is None else payload
    return result


class CalendarTests(unittest.TestCase):
    def test_offsets_normalized_and_only_relevant_high_events_selected(self):
        snapshot = parse_calendar(feed(), NOW)
        self.assertEqual(len(snapshot.events), 3)
        self.assertEqual(snapshot.events[1]['ts'], parse_ts('2026-12-30T12:08:00Z'))
        self.assertTrue(snapshot.coverage_start <= NOW < snapshot.coverage_end)

    def test_relevant_holiday_blocks_whole_day(self):
        holiday = parse_calendar(feed(), NOW).events[-1]
        self.assertEqual(holiday['block_end'] - holiday['block_start'], 86400)
        source = Mock(spec=['fetch_calendar'])
        source.fetch_calendar.return_value = [holiday]
        news = NewsFilter(source)
        with patch('ryuuk.news.time.time', return_value=holiday['ts']+3600):
            news.refresh()
            self.assertTrue(news.blocked())

    def test_empty_unknown_naive_or_old_week_fails_closed(self):
        bad = []
        for field, value in [('date', '2026-12-30T12:00:00'), ('date', 'unknown'),
                             ('date', '2026-12-23T12:00:00Z'), ('impact', 'Unknown'), ('title', '')]:
            rows = [deepcopy(feed()[0])]
            rows[0][field] = value
            bad.append(rows)
        for payload in [[], {}, *bad]:
            with self.subTest(payload=payload), self.assertRaises(CalendarFeedError):
                parse_calendar(payload, NOW)

    def test_mixed_weeks_rejected(self):
        rows = feed()
        rows[1]['date'] = '2027-01-06T07:08:00-05:00'
        with self.assertRaises(CalendarFeedError):
            parse_calendar(rows, NOW)

    def test_snapshot_expires_at_week_boundary_even_if_recently_downloaded(self):
        snapshot = parse_calendar(feed(), NOW)
        with self.assertRaises(CalendarFeedError):
            snapshot.validate(snapshot.coverage_end)

    def test_independent_calendar_request_does_not_send_market_key(self):
        client = TwelveDataClient('PRIVATE-API-KEY')
        with patch('ryuuk.calendar_feed.time.time', return_value=NOW), \
             patch('ryuuk.calendar_feed.time.monotonic', return_value=1), \
             patch('ryuuk.calendar_feed.requests.get', return_value=response()) as get:
            self.assertEqual(len(client.fetch_calendar()), 3)
        self.assertEqual(get.call_args.args[0], CALENDAR_URL)
        self.assertNotIn('PRIVATE-API-KEY', str(get.call_args))
        self.assertNotIn('params', get.call_args.kwargs)

    def test_success_is_cached_and_failure_has_backoff(self):
        source = WeeklyCalendar()
        with patch('ryuuk.calendar_feed.time.time', return_value=NOW), \
             patch('ryuuk.calendar_feed.time.monotonic', return_value=1), \
             patch('ryuuk.calendar_feed.requests.get', return_value=response()) as get:
            source.fetch()
            source.fetch()
            self.assertEqual(get.call_count, 1)
        failed = WeeklyCalendar()
        reply = response(code=429)
        reply.headers = {'Retry-After': '1800'}
        with patch('ryuuk.calendar_feed.time.time', return_value=NOW), \
             patch('ryuuk.calendar_feed.time.monotonic', return_value=1), \
             patch('ryuuk.calendar_feed.requests.get', return_value=reply) as get:
            for _ in range(2):
                with self.assertRaises(CalendarFeedError):
                    failed.fetch()
            self.assertEqual(get.call_count, 1)
            self.assertEqual(failed._next_attempt, 1801)

    def test_cached_fetch_does_not_reset_news_freshness(self):
        client = TwelveDataClient('secret')
        news = NewsFilter(client)
        with patch('ryuuk.calendar_feed.time.time', return_value=NOW), \
             patch('ryuuk.calendar_feed.time.monotonic', return_value=1), \
             patch('ryuuk.calendar_feed.requests.get', return_value=response()):
            news.refresh()
        self.assertTrue(news.available)
        with patch('ryuuk.calendar_feed.time.time', return_value=NOW+901), \
             patch('ryuuk.calendar_feed.time.monotonic', return_value=2):
            news.refresh()
        self.assertEqual(news.last_success, NOW)
        self.assertTrue(news.blocked(NOW+1801))

    def test_errors_do_not_disclose_response_body_or_urls(self):
        source = WeeklyCalendar()
        with patch('ryuuk.calendar_feed.requests.get', side_effect=requests.ConnectionError('PRIVATE-URL')):
            with self.assertRaises(CalendarFeedError) as error:
                source.fetch()
        self.assertNotIn('PRIVATE-URL', str(error.exception))

    def test_iso_timestamp_parser_handles_offsets_and_bad_numbers(self):
        self.assertEqual(parse_ts('2026-12-30T07:00:00-05:00'), NOW)
        self.assertEqual(parse_ts('2026-12-30 12:00:00'), NOW)
        for value in ('nan', 'inf', None, True, 'bad-date'):
            self.assertEqual(parse_ts(value), 0)
