"""Offline smoke and regression checks; never use a real database or API."""
import contextlib
import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ryuuk.config import Config
from ryuuk.db import SQLiteDatabase, get_database
from ryuuk.data import DemoDataSource, get_source
from ryuuk import main


class ConfigTests(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict(os.environ, {"RYUUK_ENV_FILE": "/nonexistent/ryuuk.env"}, clear=True)
        self.env.start()
        self.addCleanup(self.env.stop)

    def test_no_credentials_defaults_to_local_demo(self):
        cfg = Config()
        self.assertTrue(cfg.use_demo_data)
        self.assertEqual(cfg.supabase_db_url, "")
        self.assertIsInstance(get_source(cfg), DemoDataSource)

    def test_environment_overrides(self):
        with patch.dict(os.environ, {"TWELVEDATA_API_KEY": "test-key", "PAYOUT_PERCENT": "75"}):
            cfg = Config()
        self.assertFalse(cfg.use_demo_data)
        self.assertEqual(cfg.payout_percent, 75)
        self.assertEqual(cfg.twelvedata_api_key, "test-key")

    def test_repr_hides_credentials(self):
        cfg = Config(twelvedata_api_key="private-api", telegram_bot_token="private-token",
                     supabase_db_url="private-db")
        for secret in ("private-api", "private-token", "private-db"):
            self.assertNotIn(secret, repr(cfg))

    def test_invalid_command_has_no_startup_side_effects(self):
        with patch.object(main.sys, "argv", ["ryuuk", "invalid"]), \
             patch.object(main, "get_config") as config, \
             patch.object(main, "get_database") as database, \
             patch.object(main, "get_source") as source, \
             contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit) as error:
                main.main()
        self.assertEqual(error.exception.code, 1)
        config.assert_not_called()
        database.assert_not_called()
        source.assert_not_called()


class DatabaseTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.db = SQLiteDatabase(str(Path(directory.name) / "test.db"))

    def test_candle_upsert_and_order(self):
        row = dict(pair="EUR/USD", timeframe="1m", ts=100, open=1, high=2,
                   low=1, close=2, volume=0)
        self.assertEqual(self.db.upsert_candles([]), 0)
        self.db.upsert_candles([row, dict(row, ts=200)])
        self.db.upsert_candles([dict(row, close=1.5)])
        rows = self.db.get_candles("EUR/USD", "1m")
        self.assertEqual([r["ts"] for r in rows], [200, 100])
        self.assertEqual(rows[1]["close"], 1.5)
        self.assertEqual(self.db.get_candles("GBP/USD", "1m"), [])

    def test_model_registration_leaves_one_active(self):
        self.db.register_model({"win_rate": 0.5}, "first.pkl")
        latest = self.db.register_model({"win_rate": 0.6}, "second.pkl")
        self.assertEqual(self.db.active_model()["id"], latest)
        with self.db._conn() as connection:
            count = connection.execute("SELECT COUNT(*) FROM models WHERE is_active=1").fetchone()[0]
        self.assertEqual(count, 1)

    def test_database_factory_uses_sqlite_when_unconfigured(self):
        from types import SimpleNamespace
        cfg = SimpleNamespace(supabase_db_url="", db_path=self.db.path)
        self.assertIsInstance(get_database(cfg), SQLiteDatabase)


if __name__ == "__main__":
    unittest.main()
