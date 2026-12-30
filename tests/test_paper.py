import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from ryuuk.config import Config
from ryuuk.db import SQLiteDatabase
from ryuuk.paper import PaperEngine
from ryuuk.predictor import Signal
from ryuuk.settlement import paper_result


def history(end=3000):
    return [dict(ts=t, open=1., close=1.01, high=1.02, low=.99, volume=1)
            for t in range(end-40*60, end, 60)]


class FakePredictor:
    model = SimpleNamespace(trained_at='test')
    def predict(self, rows, tf, now=None):
        return Signal(rows[-1]['ts']+60, 'EUR/USD', tf, 1, .8, 1, 1.1, .9, 'trending')


class PaperTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        with patch.dict(os.environ, {'RYUUK_ENV_FILE': '/nonexistent'}, clear=True):
            self.cfg = Config()
        self.db = SQLiteDatabase(str(Path(self.directory.name) / 'test.db'))
        self.engine = PaperEngine(self.db, FakePredictor(), self.cfg)
        self.engine.start()

    def drain(self):
        for e in list(self.engine.state['outbox']):
            self.engine.acknowledge(e['id'])

    def test_wait_for_result_and_delivery_before_next_signal(self):
        self.engine.tick(history(), 3000)
        self.assertIsNotNone(self.engine.state['pending'])
        self.engine.tick(history(), 3001)
        self.assertEqual(len(self.db.get_recent_signals('EUR/USD')), 1)
        self.drain()
        self.engine.tick(history(3060), 3060)
        self.assertEqual(self.engine.state['completed'], 1)
        self.assertEqual(self.engine.state['outbox'][0]['kind'], 'result')
        self.engine.tick(history(3300), 3300)
        self.assertEqual(len(self.db.get_recent_signals('EUR/USD')), 1)
        self.drain()
        self.engine.tick(history(3300), 3300)
        self.assertEqual(len(self.db.get_recent_signals('EUR/USD')), 2)

    def test_restart_settles_exactly_once(self):
        self.engine.tick(history(), 3000)
        self.drain()
        restarted = PaperEngine(self.db, FakePredictor(), self.cfg)
        restarted.tick(history(3060), 3060)
        restarted.tick(history(3060), 3061)
        self.assertEqual(len(self.db.recent_trades('EUR/USD')), 1)
        self.assertEqual(restarted.state['completed'], 1)
        self.assertEqual(restarted.state['wins'], 1)

    def test_stop_keeps_pending_result(self):
        self.engine.tick(history(), 3000)
        self.engine.stop()
        self.drain()
        self.engine.tick(history(3060), 3060)
        self.assertFalse(self.engine.state['active'])
        self.assertEqual(self.engine.state['outbox'][0]['kind'], 'result')

    def test_stale_data_and_same_slot_do_not_generate(self):
        self.engine.tick(history(), 3100)
        self.assertIsNone(self.engine.state['pending'])
        self.engine.predictor.predict = lambda *a, **k: None
        self.engine.tick(history(), 3000)
        self.drain()
        self.engine.tick(history(), 3001)
        self.assertEqual(self.engine.state['avoids'], 1)

    def test_more_than_two_avoids_does_not_force_trade_or_stop(self):
        self.engine.predictor.predict = lambda *a, **k: None
        for now in (3000, 3300, 3600):
            self.engine.tick(history(now), now)
            self.drain()
        self.assertTrue(self.engine.state['active'])
        self.assertEqual(self.engine.state['avoids'], 3)
        self.assertEqual(self.db.get_recent_signals('EUR/USD'), [])

    def test_gap_at_expiry_is_void_not_invented_win(self):
        self.engine.tick(history(), 3000)
        self.drain()
        self.engine.tick([c for c in history(3300) if c['ts'] != 3000], 3300)
        self.assertEqual(self.db.recent_trades('EUR/USD')[0]['result'], 'void')
        self.assertEqual(self.engine.state['completed'], 0)

    def test_flat_candle_is_not_short_win(self):
        trade = paper_result(dict(id=1, direction=-1, pair='EUR/USD'),
                             dict(ts=3000, open=1, close=1), 80)
        self.assertEqual(trade['result'], 'loss')

    def test_atomic_state_and_order(self):
        self.engine.tick(history(), 3000)
        state = self.db.load_paper_state()
        self.assertEqual(state['pending']['id'], self.db.get_recent_signals('EUR/USD')[0]['id'])

    def test_twenty_trade_session_reports_all_losses_and_then_finishes(self):
        for i in range(20):
            now = 3000 + i*300
            self.engine.tick(history(now), now)
            self.drain()
            rows = history(now+60)
            if i < 3:
                rows[-1]['close'] = .98  # three losses must not be hidden or stop paper testing
            self.engine.tick(rows, now+60)
            self.drain()
        self.assertEqual(self.engine.state['completed'], 20)
        self.assertEqual(self.engine.state['losses'], 3)
        self.assertFalse(self.engine.state['active'])
        self.assertEqual(len(self.db.recent_trades('EUR/USD')), 20)

    def test_transaction_failure_does_not_leave_in_memory_pending(self):
        original = self.db.save_paper_state
        def fail(state, **kwargs):
            if kwargs.get('signal'):
                raise OSError('disk full')
            return original(state, **kwargs)
        with patch.object(self.db, 'save_paper_state', side_effect=fail):
            with self.assertRaises(OSError):
                self.engine.tick(history(), 3000)
        self.assertIsNone(self.engine.state['pending'])
        self.assertEqual(self.engine.state['outbox'], [])
        self.assertEqual(self.db.get_recent_signals('EUR/USD'), [])

    def test_failed_signal_insert_rolls_back_state_and_db(self):
        state = self.db.load_paper_state()
        state['pending'] = {'id': None}
        signal = dict(ts=3000, pair=None, timeframe='1m', direction=1, confidence=.8,
                      entry=1, target=2, stop=.5, regime='ranging')
        with self.assertRaises(Exception):
            self.db.save_paper_state(state, signal=signal)
        self.assertIsNone(self.db.load_paper_state()['pending'])
        self.assertEqual(self.db.get_recent_signals('EUR/USD'), [])

    def test_stale_market_sends_avoid_on_scheduled_check(self):
        self.engine.tick(history(2700), 3000)
        self.assertEqual(self.engine.state['avoids'], 1)
        self.assertIn('stale', self.engine.state['outbox'][0]['text'])
