"""Database layer: Supabase (Postgres) primary, SQLite fallback for offline/demo.

Same interface either way, so the rest of the app never cares which backend is live:
  candles, signals, trades, models, metrics
"""
from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .paper_db import PaperStateMixin


# ---------------------------------------------------------------- SQLite ----
_SCHEMA = """
CREATE TABLE IF NOT EXISTS candles (
    pair TEXT NOT NULL, timeframe TEXT NOT NULL, ts INTEGER NOT NULL,
    open REAL, high REAL, low REAL, close REAL, volume REAL,
    PRIMARY KEY (pair, timeframe, ts)
);
CREATE INDEX IF NOT EXISTS idx_candles_ts ON candles(pair, timeframe, ts);
CREATE TABLE IF NOT EXISTS signals (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts INTEGER NOT NULL, pair TEXT NOT NULL, timeframe TEXT NOT NULL,
    direction TEXT, confidence REAL, entry REAL, target REAL, stop REAL,
    regime TEXT, vote_json TEXT, model_prob REAL, created_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_signals_ts ON signals(pair, timeframe, ts);
CREATE TABLE IF NOT EXISTS trades (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    signal_id INTEGER REFERENCES signals(id),
    ts INTEGER NOT NULL, pair TEXT NOT NULL, direction TEXT,
    stake REAL, payout REAL, result TEXT, pnl REAL, entry REAL, exit REAL, closed_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_trades_ts ON trades(pair, ts);
CREATE TABLE IF NOT EXISTS models (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    trained_at TEXT, metrics_json TEXT, model_path TEXT,
    is_active INTEGER DEFAULT 0, note TEXT
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_trades_signal_unique ON trades(signal_id);
CREATE TABLE IF NOT EXISTS runtime_state (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS metrics (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT, phase TEXT, trades INTEGER, wins INTEGER, losses INTEGER,
    win_rate REAL, expectancy REAL, detail_json TEXT
);
"""


class SQLiteDatabase(PaperStateMixin):
    def __init__(self, path: str = "ryuuk.db"):
        self.path = path
        self._lock = threading.Lock()
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.executescript(_SCHEMA)

    @contextmanager
    def _conn(self):
        conn = sqlite3.connect(self.path, timeout=30)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def upsert_candles(self, rows: list[dict]) -> int:
        if not rows:
            return 0
        with self._lock, self._conn() as c:
            c.executemany(
                "INSERT OR REPLACE INTO candles (pair, timeframe, ts, open, high, low, close, volume) "
                "VALUES (:pair, :timeframe, :ts, :open, :high, :low, :close, :volume)",
                rows,
            )
        return len(rows)

    def get_candles(self, pair: str, timeframe: str, limit: int = 2000) -> list[dict]:
        with self._conn() as c:
            cur = c.execute(
                "SELECT ts, open, high, low, close, volume FROM candles "
                "WHERE pair=? AND timeframe=? ORDER BY ts DESC LIMIT ?",
                (pair, timeframe, limit),
            )
            return [dict(r) for r in cur.fetchall()]

    def prune_candles(self, retention_days: int = 120) -> int:
        cutoff = int((datetime.now(timezone.utc) - timedelta(days=retention_days)).timestamp())
        with self._lock, self._conn() as c:
            return c.execute("DELETE FROM candles WHERE ts < ?", (cutoff,)).rowcount

    def save_signal(self, sig: dict) -> int:
        with self._lock, self._conn() as c:
            cur = c.execute(
                "INSERT INTO signals (ts, pair, timeframe, direction, confidence, entry, target, stop,"
                " regime, vote_json, model_prob, created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (sig["ts"], sig["pair"], sig["timeframe"], sig["direction"], sig["confidence"],
                 sig["entry"], sig["target"], sig["stop"], sig.get("regime"),
                 json.dumps(sig.get("votes", {})), sig.get("model_prob"),
                 datetime.now(timezone.utc).isoformat(timespec="seconds")),
            )
            return cur.lastrowid

    def get_signals(self, pair: str, timeframe: str, limit: int = 200) -> list[dict]:
        with self._conn() as c:
            cur = c.execute(
                "SELECT * FROM signals WHERE pair=? AND timeframe=? ORDER BY ts DESC LIMIT ?",
                (pair, timeframe, limit),
            )
            return [dict(r) for r in cur.fetchall()]

    def get_signal_by_id(self, signal_id: int) -> dict | None:
        with self._conn() as c:
            cur = c.execute("SELECT * FROM signals WHERE id=?", (signal_id,))
            row = cur.fetchone()
            return dict(row) if row else None

    def has_trade_for_signal(self, signal_id: int) -> bool:
        with self._conn() as c:
            cur = c.execute("SELECT 1 FROM trades WHERE signal_id=? LIMIT 1", (signal_id,))
            return cur.fetchone() is not None

    def unsettled_signals(self, pair: str, limit: int = 50) -> list[dict]:
        """Signals with no settled trade yet (for restart recovery)."""
        with self._conn() as c:
            cur = c.execute(
                "SELECT s.* FROM signals s WHERE s.pair=? AND s.id NOT IN "
                "(SELECT signal_id FROM trades WHERE signal_id IS NOT NULL) "
                "ORDER BY s.ts DESC LIMIT ?",
                (pair, limit),
            )
            return [dict(r) for r in cur.fetchall()]

    def signals_today(self, pair: str, ts_now: int | None = None) -> int:
        ts_now = ts_now or int(datetime.now(timezone.utc).timestamp())
        day_start = ts_now - (ts_now % 86400)
        with self._conn() as c:
            return c.execute(
                "SELECT COUNT(*) FROM signals WHERE pair=? AND ts >= ?", (pair, day_start)
            ).fetchone()[0]

    def get_recent_signals(self, pair: str, limit: int = 50) -> list[dict]:
        with self._conn() as c:
            cur = c.execute(
                "SELECT * FROM signals WHERE pair=? ORDER BY ts DESC LIMIT ?",
                (pair, limit),
            )
            return [dict(r) for r in cur.fetchall()]

    def save_trade(self, t: dict) -> int:
        with self._lock, self._conn() as c:
            cur = c.execute(
                "INSERT INTO trades (signal_id, ts, pair, direction, stake, payout, result, pnl, entry, exit, closed_at)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (t.get("signal_id"), t["ts"], t["pair"], t["direction"], t.get("stake", 0),
                 t.get("payout", 0), t["result"], t.get("pnl", 0),
                 t.get("entry"), t.get("exit"),
                 datetime.now(timezone.utc).isoformat(timespec="seconds")),
            )
            return cur.lastrowid

    def recent_trades(self, pair: str, limit: int = 100) -> list[dict]:
        with self._conn() as c:
            cur = c.execute(
                "SELECT * FROM trades WHERE pair=? ORDER BY ts DESC LIMIT ?", (pair, limit)
            )
            return [dict(r) for r in cur.fetchall()]

    def loss_budget_status(self, pair: str, window: int = 20) -> dict:
        from .config import get_config
        trades = self.recent_trades(pair, limit=window)
        wins = sum(1 for t in trades if t["result"] == "win")
        losses = sum(1 for t in trades if t["result"] == "loss")
        return {"trades": len(trades), "wins": wins, "losses": losses,
                "breached": losses > get_config().max_loss_in_20}

    def register_model(self, metrics: dict, model_path: str, note: str = "") -> int:
        with self._lock, self._conn() as c:
            c.execute("UPDATE models SET is_active=0")
            cur = c.execute(
                "INSERT INTO models (trained_at, metrics_json, model_path, is_active, note) VALUES (?,?,?,1,?)",
                (datetime.now(timezone.utc).isoformat(timespec="seconds"),
                 json.dumps(metrics), model_path, note),
            )
            return cur.lastrowid

    def active_model(self) -> dict | None:
        with self._conn() as c:
            cur = c.execute("SELECT * FROM models WHERE is_active=1 ORDER BY id DESC LIMIT 1")
            row = cur.fetchone()
            return dict(row) if row else None

    def log_metrics(self, phase: str, trades: int, wins: int, losses: int,
                    expectancy: float, detail: dict | None = None):
        with self._lock, self._conn() as c:
            c.execute(
                "INSERT INTO metrics (ts, phase, trades, wins, losses, win_rate, expectancy, detail_json)"
                " VALUES (?,?,?,?,?,?,?,?)",
                (datetime.now(timezone.utc).isoformat(timespec="seconds"), phase, trades, wins,
                 losses, wins / trades if trades else 0.0, expectancy, json.dumps(detail or {})),
            )


# ---------------------------------------------------------------- Supabase ----
class SupabaseDatabase(PaperStateMixin):
    """Postgres backend on Supabase. Single autocommit connection, lock-guarded."""

    def __init__(self, db_url: str):
        import psycopg
        self._lock = threading.Lock()
        self._conn = psycopg.connect(db_url, autocommit=True)
        # sanity check
        with self._conn.cursor() as cur:
            cur.execute("SELECT 1")
            cur.fetchone()
        self._execute("CREATE TABLE IF NOT EXISTS runtime_state (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        self._execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_trades_signal_unique ON trades(signal_id)")

    def _execute(self, sql: str, params: tuple | list | None = None):
        with self._lock:
            with self._conn.cursor() as cur:
                cur.execute(sql, params)
                if cur.description:
                    return [dict(zip([d.name for d in cur.description], row))
                            for row in cur.fetchall()]
                return cur.rowcount

    def upsert_candles(self, rows: list[dict]) -> int:
        if not rows:
            return 0
        with self._lock:
            with self._conn.cursor() as cur:
                cur.executemany(
                    "INSERT INTO candles (pair, timeframe, ts, open, high, low, close, volume) "
                    "VALUES (%(pair)s, %(timeframe)s, %(ts)s, %(open)s, %(high)s, %(low)s, %(close)s, %(volume)s) "
                    "ON CONFLICT (pair, timeframe, ts) DO UPDATE SET "
                    "open=EXCLUDED.open, high=EXCLUDED.high, low=EXCLUDED.low, close=EXCLUDED.close, "
                    "volume=EXCLUDED.volume",
                    rows,
                )
        return len(rows)

    def get_candles(self, pair: str, timeframe: str, limit: int = 2000) -> list[dict]:
        return self._execute(
            "SELECT ts, open, high, low, close, volume FROM candles "
            "WHERE pair=%s AND timeframe=%s ORDER BY ts DESC LIMIT %s",
            (pair, timeframe, limit),
        )

    def prune_candles(self, retention_days: int = 120) -> int:
        cutoff = int((datetime.now(timezone.utc) - timedelta(days=retention_days)).timestamp())
        return self._execute("DELETE FROM candles WHERE ts < %s", (cutoff,))

    def save_signal(self, sig: dict) -> int:
        rows = self._execute(
            "INSERT INTO signals (ts, pair, timeframe, direction, confidence, entry, target, stop,"
            " regime, vote_json, model_prob) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) RETURNING id",
            (sig["ts"], sig["pair"], sig["timeframe"], sig["direction"], sig["confidence"],
             sig["entry"], sig["target"], sig["stop"], sig.get("regime"),
             json.dumps(sig.get("votes", {})), sig.get("model_prob")),
        )
        return rows[0]["id"] if rows else 0

    def get_signals(self, pair: str, timeframe: str, limit: int = 200) -> list[dict]:
        return self._execute(
            "SELECT * FROM signals WHERE pair=%s AND timeframe=%s ORDER BY ts DESC LIMIT %s",
            (pair, timeframe, limit),
        )

    def get_signal_by_id(self, signal_id: int) -> dict | None:
        rows = self._execute("SELECT * FROM signals WHERE id=%s", (signal_id,))
        return rows[0] if rows else None

    def has_trade_for_signal(self, signal_id: int) -> bool:
        rows = self._execute(
            "SELECT 1 AS x FROM trades WHERE signal_id=%s LIMIT 1", (signal_id,))
        return bool(rows)

    def unsettled_signals(self, pair: str, limit: int = 50) -> list[dict]:
        rows = self._execute(
            "SELECT s.* FROM signals s WHERE s.pair=%s AND s.id NOT IN "
            "(SELECT signal_id FROM trades WHERE signal_id IS NOT NULL) "
            "ORDER BY s.ts DESC LIMIT %s", (pair, limit))
        return rows

    def signals_today(self, pair: str, ts_now: int | None = None) -> int:
        ts_now = ts_now or int(datetime.now(timezone.utc).timestamp())
        day_start = ts_now - (ts_now % 86400)
        rows = self._execute(
            "SELECT COUNT(*) AS n FROM signals WHERE pair=%s AND ts >= %s", (pair, day_start))
        return rows[0]["n"] if rows else 0

    def get_recent_signals(self, pair: str, limit: int = 50) -> list[dict]:
        return self._execute(
            "SELECT * FROM signals WHERE pair=%s ORDER BY ts DESC LIMIT %s", (pair, limit))

    def save_trade(self, t: dict) -> int:
        rows = self._execute(
            "INSERT INTO trades (signal_id, ts, pair, direction, stake, payout, result, pnl, entry, exit)"
            " VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) RETURNING id",
            (t.get("signal_id"), t["ts"], t["pair"], t["direction"], t.get("stake", 0),
             t.get("payout", 0), t["result"], t.get("pnl", 0), t.get("entry"), t.get("exit")),
        )
        return rows[0]["id"] if rows else 0

    def recent_trades(self, pair: str, limit: int = 100) -> list[dict]:
        return self._execute(
            "SELECT * FROM trades WHERE pair=%s ORDER BY ts DESC LIMIT %s", (pair, limit))

    def loss_budget_status(self, pair: str, window: int = 20) -> dict:
        from .config import get_config
        trades = self.recent_trades(pair, limit=window)
        wins = sum(1 for t in trades if t["result"] == "win")
        losses = sum(1 for t in trades if t["result"] == "loss")
        return {"trades": len(trades), "wins": wins, "losses": losses,
                "breached": losses > get_config().max_loss_in_20}

    def register_model(self, metrics: dict, model_path: str, note: str = "") -> int:
        with self._lock, self._conn.transaction():
            self._conn.execute("UPDATE models SET is_active=0")
            row = self._conn.execute(
                "INSERT INTO models (trained_at,metrics_json,model_path,is_active,note) "
                "VALUES (%s,%s,%s,1,%s) RETURNING id",
                (datetime.now(timezone.utc).isoformat(timespec="seconds"),
                 json.dumps(metrics), model_path, note)).fetchone()
            return row[0]

    def active_model(self) -> dict | None:
        rows = self._execute(
            "SELECT * FROM models WHERE is_active=1 ORDER BY id DESC LIMIT 1")
        return rows[0] if rows else None

    def log_metrics(self, phase: str, trades: int, wins: int, losses: int,
                    expectancy: float, detail: dict | None = None):
        self._execute(
            "INSERT INTO metrics (ts, phase, trades, wins, losses, win_rate, expectancy, detail_json)"
            " VALUES (now(), %s,%s,%s,%s,%s,%s,%s)",
            (phase, trades, wins, losses, wins / trades if trades else 0.0,
             expectancy, json.dumps(detail or {})),
        )


def get_database(cfg) -> SQLiteDatabase | SupabaseDatabase:
    """Supabase when configured, SQLite otherwise (demo/offline mode)."""
    if cfg.supabase_db_url:
        return SupabaseDatabase(cfg.supabase_db_url)
    return SQLiteDatabase(cfg.db_path)
