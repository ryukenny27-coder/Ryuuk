-- Provision once using an authorized database administrator. No embedded credentials.

CREATE TABLE IF NOT EXISTS candles (
    pair TEXT NOT NULL, timeframe TEXT NOT NULL, ts BIGINT NOT NULL,
    open DOUBLE PRECISION, high DOUBLE PRECISION, low DOUBLE PRECISION, close DOUBLE PRECISION, volume DOUBLE PRECISION,
    PRIMARY KEY (pair, timeframe, ts)
);
CREATE INDEX IF NOT EXISTS idx_candles_ts ON candles(pair, timeframe, ts);
CREATE TABLE IF NOT EXISTS signals (
    id BIGSERIAL PRIMARY KEY,
    ts BIGINT NOT NULL, pair TEXT NOT NULL, timeframe TEXT NOT NULL,
    direction TEXT, confidence DOUBLE PRECISION, entry DOUBLE PRECISION, target DOUBLE PRECISION, stop DOUBLE PRECISION,
    regime TEXT, vote_json TEXT, model_prob DOUBLE PRECISION, created_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_signals_ts ON signals(pair, timeframe, ts);
CREATE TABLE IF NOT EXISTS trades (
    id BIGSERIAL PRIMARY KEY,
    signal_id BIGINT REFERENCES signals(id),
    ts BIGINT NOT NULL, pair TEXT NOT NULL, direction TEXT,
    stake DOUBLE PRECISION, payout DOUBLE PRECISION, result TEXT, pnl DOUBLE PRECISION, entry DOUBLE PRECISION, exit DOUBLE PRECISION, closed_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_trades_ts ON trades(pair, ts);
CREATE TABLE IF NOT EXISTS models (
    id BIGSERIAL PRIMARY KEY,
    trained_at TEXT, metrics_json TEXT, model_path TEXT,
    is_active INTEGER DEFAULT 0, note TEXT
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_trades_signal_unique ON trades(signal_id);
CREATE TABLE IF NOT EXISTS runtime_state (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS metrics (
    id BIGSERIAL PRIMARY KEY,
    ts TEXT, phase TEXT, trades INTEGER, wins INTEGER, losses INTEGER,
    win_rate DOUBLE PRECISION, expectancy DOUBLE PRECISION, detail_json TEXT
);

ALTER TABLE candles ENABLE ROW LEVEL SECURITY;

ALTER TABLE signals ENABLE ROW LEVEL SECURITY;

ALTER TABLE trades ENABLE ROW LEVEL SECURITY;

ALTER TABLE models ENABLE ROW LEVEL SECURITY;

ALTER TABLE metrics ENABLE ROW LEVEL SECURITY;

ALTER TABLE runtime_state ENABLE ROW LEVEL SECURITY;

-- No client policies: access through the authorized server-side DB connection only.
-- Use the table owner or a trusted server role with explicit RLS policies.
-- Do not grant application-table access to public anon/authenticated roles.
