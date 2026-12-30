import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from ryuuk.backtest import backtest
from ryuuk.config import Config
from ryuuk.data import DemoDataSource
from ryuuk.db import SQLiteDatabase
from ryuuk.paper import PaperEngine
from ryuuk.runtime import PaperService, single_instance
from test_paper import FakePredictor, history
from test_upgrades import constant_model


class RuntimeTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        with patch.dict(os.environ, {'RYUUK_ENV_FILE': '/nonexistent'}, clear=True):
            self.cfg = Config(state_dir=directory.name)
        self.db = SQLiteDatabase(str(self.root / 'test.db'))
        self.client = Mock()
        self.service = PaperService(self.db, DemoDataSource(), self.cfg, telegram=self.client)

    async def test_failed_delivery_retains_result_and_blocks_new_signals(self):
        engine = self.service.engine
        engine.queue('WIN · paper', 'result')
        engine.save()
        self.client.send.side_effect = RuntimeError('offline')
        with self.assertRaises(RuntimeError):
            await self.service.deliver()
        self.assertEqual(engine.state['outbox'][0]['kind'], 'result')
        self.client.send.side_effect = None
        await self.service.deliver()
        self.assertEqual(engine.state['outbox'], [])
        self.assertEqual(self.db.load_paper_state()['outbox'], [])

    async def test_expired_alert_is_marked_historical(self):
        self.service.engine.queue('LONG', 'signal')
        self.service.engine.state['outbox'][0]['expires'] = 1
        self.service.engine.save()
        await self.service.deliver()
        self.assertIn('EXPIRED', self.client.send.call_args.args[0])

    async def test_new_promoted_model_is_reloaded_in_memory(self):
        path = self.root / 'accepted.json'
        constant_model(path, 1, 'accepted')
        self.db.register_model({}, str(path))
        self.assertTrue(self.service.reload_model())
        self.assertEqual(self.service.predictor.model.trained_at, 'accepted')

    async def test_repair_does_not_clear_losses_or_pending(self):
        self.service.engine.state['losses'] = 5
        with patch.object(self.service, 'refresh', side_effect=RuntimeError('offline')):
            await self.service.repair()
        self.assertEqual(self.service.engine.state['losses'], 5)
        self.assertIn('Data unavailable', self.service.engine.state['outbox'][0]['text'])

    async def test_single_instance_lock(self):
        with single_instance(self.db, self.cfg):
            with self.assertRaises(RuntimeError):
                with single_instance(self.db, self.cfg):
                    pass

    async def test_switching_demo_to_live_requires_separate_database(self):
        self.service.engine.save()
        self.cfg.use_demo_data = False
        with self.assertRaises(ValueError):
            PaperEngine(self.db, FakePredictor(), self.cfg)

    async def test_backtest_restores_live_gates_even_on_error(self):
        predictor = self.service.predictor
        with patch.object(predictor, 'predict', side_effect=ValueError('test')):
            with self.assertRaises(ValueError):
                backtest(predictor, history(), '1m')
        self.assertTrue(predictor.respect_session)
        self.assertFalse(predictor.respect_budget)
        self.assertIs(predictor.news, self.service.news)

    async def test_heartbeat_validity(self):
        from ryuuk.health import healthy
        from ryuuk.storage import write_json
        self.assertFalse(healthy(self.cfg.state_dir, 3000))
        path = self.root / 'heartbeat.json'
        write_json(path, {'updated_at': 2990})
        self.assertTrue(healthy(self.cfg.state_dir, 3000))
        self.assertFalse(healthy(self.cfg.state_dir, 4000))
        path.write_text('corrupt')
        self.assertFalse(healthy(self.cfg.state_dir, 3000))

    async def test_refresh_integration_persists_valid_data(self):
        with patch('ryuuk.data.time.time', return_value=6000), patch('ryuuk.runtime.time.time', return_value=6000):
            rows = await self.service.refresh()
        self.assertTrue(rows)
        self.assertTrue(self.db.get_candles('EUR/USD', '1m'))
        self.assertEqual(self.service.engine.state['last_data_ts'], 5940)

    async def test_model_reload_keeps_current_model_if_artifact_broken(self):
        before = self.service.predictor.model
        self.db.register_model({}, str(self.root / 'missing.json'))
        self.assertFalse(self.service.reload_model())
        self.assertIs(self.service.predictor.model, before)
