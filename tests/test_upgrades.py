import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ryuuk.config import Config
from ryuuk.data import DemoDataSource
from ryuuk.db import SQLiteDatabase
from ryuuk.model import SignalModel
from ryuuk.storage import write_json
from ryuuk.trainer import Trainer
from test_paper import history


def constant_model(path, direction, name):
    model = SignalModel()
    model.weights, model.mean, model.std = [0.] * 9, [0.] * 9, [1.] * 9
    model.bias = direction * 2
    model.model = dict(weights=model.weights, mean=model.mean, std=model.std, bias=model.bias)
    model.data_mode, model.step, model.trained_at = 'demo', 60, name
    model.save(str(path))
    return model


class UpgradeTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        with patch.dict(os.environ, {'RYUUK_ENV_FILE': '/nonexistent'}, clear=True):
            self.cfg = Config(state_dir=directory.name, shadow_min_samples=2)
        self.db = SQLiteDatabase(str(self.root / 'test.db'))
        self.trainer = Trainer(self.db, DemoDataSource(), self.cfg)
        active = self.root / 'active.json'
        constant_model(active, -1, 'old')
        self.db.register_model({}, str(active))
        candidate = self.root / 'new.json'
        constant_model(candidate, 1, 'new')
        write_json(self.trainer.candidate_path, dict(path=str(candidate), metrics={}, observed=0,
                   candidate_wins=0, active_wins=0, last_ts=2940, pending=None, active_version='old'))

    def test_shadow_predicts_before_target_and_promotes_only_after_enough_results(self):
        self.assertFalse(self.trainer.observe(history(3060)))
        state = json.loads(self.trainer.candidate_path.read_text())
        self.assertEqual(state['observed'], 0)
        self.assertEqual(state['pending']['ts'], 3060)
        self.assertFalse(self.trainer.observe(history(3120)))
        self.assertEqual(self.trainer.load_active().trained_at, 'old')
        self.assertTrue(self.trainer.observe(history(3180)))
        self.assertEqual(self.trainer.load_active().trained_at, 'new')
        self.assertFalse(self.trainer.candidate_path.exists())

    def test_same_candle_cannot_inflate_shadow_sample_count(self):
        self.trainer.observe(history(3060))
        for _ in range(4):
            self.trainer.observe(history(3060))
        self.assertEqual(json.loads(self.trainer.candidate_path.read_text())['observed'], 0)

    def test_demo_model_cannot_load_in_live_mode(self):
        self.trainer.mode = 'live'
        self.assertIsNone(self.trainer.load_active())

    def test_duplicate_training_is_not_started(self):
        with patch.object(self.trainer.source, 'fetch_history') as fetch:
            self.assertIsNone(self.trainer.run())
        fetch.assert_not_called()

    def test_bad_candidate_is_rejected_after_shadow_results(self):
        constant_model(self.root / 'new.json', -1, 'new')
        self.trainer.observe(history(3060))
        self.trainer.observe(history(3120))
        self.assertFalse(self.trainer.observe(history(3180)))
        self.assertEqual(self.trainer.load_active().trained_at, 'old')
        self.assertFalse(self.trainer.candidate_path.exists())

    def test_real_training_bootstrap_then_reject_unchanged_model(self):
        from test_learning import candles
        self.trainer.candidate_path.unlink()
        with self.db._conn() as connection:
            connection.execute('DELETE FROM models')
        self.cfg.train_min_samples = 100
        self.cfg.validation_min_samples = 20
        rows = candles(201)[1:]
        with patch.object(self.trainer.source, 'fetch_history', return_value=rows):
            result = self.trainer.run()
            self.assertTrue(result['promoted'])
            self.assertEqual(result['metrics']['label_version'], 2)
            self.assertIsNotNone(self.trainer.load_active())
            self.assertIsNone(self.trainer.run())
            self.assertIn('did not beat', self.trainer.last_status)

    def test_training_failure_status_never_contains_provider_secret(self):
        self.trainer.candidate_path.unlink()
        with patch.object(self.trainer.source, 'fetch_history', side_effect=ValueError('SECRET')):
            self.assertIsNone(self.trainer.run())
        self.assertNotIn('SECRET', self.trainer.last_status)
