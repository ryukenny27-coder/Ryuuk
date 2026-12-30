import contextlib
import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ryuuk.config import Config
from ryuuk.data import Candle, DemoDataSource, candle_timing, parse_ts
from ryuuk.db import SQLiteDatabase
from ryuuk.diagnostics import connection_report
from ryuuk.runtime import PaperService
from ryuuk import main
from test_paper import history


def rows(end):
    return [Candle(**row) for row in history(end)]


class TimingTests(unittest.TestCase):
    def test_reported_134_second_open_age_is_74_second_close_age(self):
        report = candle_timing(rows(5940), 60, 6014)
        self.assertEqual(report['open_age'], 134)
        self.assertEqual(report['close_age'], 74)
        self.assertFalse(report['entry_fresh'])
        self.assertFalse(report['current'])

    def test_normal_interval_can_be_current_but_outside_entry_window(self):
        report = candle_timing(rows(6000), 60, 6054)
        self.assertTrue(report['current'])
        self.assertEqual(report['close_age'], 54)
        self.assertFalse(report['entry_fresh'])

    def test_forming_candle_never_claims_feed_is_current(self):
        report = candle_timing([Candle(6000, 1, 2, .5, 1.5, 0)], 60, 6014)
        self.assertFalse(report['available'])
        self.assertFalse(report['entry_fresh'])

    def test_doctor_uses_explicit_env_loader_and_never_opens_db(self):
        with patch.dict(os.environ, {'RYUUK_ENV_FILE': '/nonexistent'}, clear=True):
            cfg = Config(supabase_db_url='postgresql://PRIVATE-NOT-USED')
        with patch.object(main.sys, 'argv', ['ryuuk', 'doctor']), \
             patch.object(main, 'get_config', return_value=cfg), \
             patch.object(main, 'get_database') as database, \
             patch.object(main, 'get_source', return_value=DemoDataSource()), \
             contextlib.redirect_stdout(io.StringIO()) as output:
            main.main()
        database.assert_not_called()
        self.assertNotIn('PRIVATE-NOT-USED', output.getvalue())
        self.assertIn('No safety gates changed', output.getvalue())

    def test_diagnostic_errors_do_not_include_credentials(self):
        source = DemoDataSource()
        with patch.dict(os.environ, {'RYUUK_ENV_FILE': '/nonexistent'}, clear=True):
            cfg = Config()
        with patch.object(source, 'fetch_history', side_effect=RuntimeError('SECRET-KEY')), \
             patch.object(source, 'fetch_calendar', side_effect=RuntimeError('SECRET-KEY')):
            output = connection_report(source, cfg)
        self.assertNotIn('SECRET-KEY', output)
        self.assertIn('BLOCKED', output)

    def test_offset_dated_candles_use_utc(self):
        self.assertEqual(parse_ts('2026-12-30T07:00:00-05:00'), parse_ts('2026-12-30T12:00:00Z'))


class RetryTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        with patch.dict(os.environ, {'RYUUK_ENV_FILE': '/nonexistent'}, clear=True):
            cfg = Config(state_dir=temporary.name)
        database = SQLiteDatabase(str(Path(temporary.name) / 'test.db'))
        self.service = PaperService(database, DemoDataSource(), cfg)
        cfg.use_demo_data = False  # exercise live retry policy without a real network
        self.clock = [6002]

    async def fake_sleep(self, delay):
        self.clock[0] += delay

    async def test_newly_published_candle_can_arrive_on_retry(self):
        with patch('ryuuk.runtime.time.time', side_effect=lambda: self.clock[0]), \
             patch('ryuuk.runtime.asyncio.sleep', side_effect=self.fake_sleep), \
             patch.object(self.service.source, 'fetch_history', side_effect=[rows(5940), rows(6000)]) as fetch:
            candles = await self.service.fetch_candles()
        self.assertEqual(fetch.call_count, 2)
        self.assertEqual(candles[-1].ts, 5940)
        self.assertTrue(self.service.last_timing['entry_fresh'])
        self.assertEqual(self.clock[0], 6012)

    async def test_delayed_feed_retries_are_bounded_and_do_not_relax_freshness(self):
        with patch('ryuuk.runtime.time.time', side_effect=lambda: self.clock[0]), \
             patch('ryuuk.runtime.asyncio.sleep', side_effect=self.fake_sleep), \
             patch.object(self.service.source, 'fetch_history', return_value=rows(5940)) as fetch:
            await self.service.fetch_candles()
        self.assertEqual(fetch.call_count, 3)
        self.assertFalse(self.service.last_timing['entry_fresh'])
        self.assertEqual(self.clock[0], 6022)
        self.assertEqual(self.service.engine.state['last_slot'], -1)

    async def test_no_extra_calls_outside_five_minute_entry_window(self):
        self.clock[0] = 6062
        with patch('ryuuk.runtime.time.time', side_effect=lambda: self.clock[0]), \
             patch('ryuuk.runtime.asyncio.sleep', side_effect=self.fake_sleep), \
             patch.object(self.service.source, 'fetch_history', return_value=rows(5940)) as fetch:
            await self.service.fetch_candles()
        self.assertEqual(fetch.call_count, 1)

    async def test_stop_during_retry_still_stops_visible_session(self):
        self.service.engine.start()
        async def sleep_and_stop(delay):
            self.clock[0] += delay
            self.service.engine.stop()
        with patch('ryuuk.runtime.time.time', side_effect=lambda: self.clock[0]), \
             patch('ryuuk.runtime.asyncio.sleep', side_effect=sleep_and_stop), \
             patch.object(self.service.source, 'fetch_history', side_effect=[rows(5940), rows(6000)]):
            await self.service.fetch_candles()
        self.assertFalse(self.service.engine.state['active'])
