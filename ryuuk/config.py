"""Central configuration for Ryuuk.

All values come from config.yaml (if present) or sensible defaults.
Nothing here requires the user to touch GitHub, Supabase, or any cloud.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field


def _load_yaml(path: str) -> dict:
    try:
        import yaml  # PyYAML is optional
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    except Exception:
        return {}


@dataclass
class Config:
    # --- Identity ---
    pair: str = "EUR/USD"

    # --- Data (Twelve Data) ---
    twelvedata_api_key: str = field(default="", repr=False)
    use_demo_data: bool = False          # True => synthetic data, no key needed

    # --- Timeframes ---
    timeframes: tuple = ("1m", "3m")

    # --- Signal policy ---
    signals_per_day_min: int = 10
    signals_per_day_max: int = 20
    confidence_threshold: float = 0.75   # base; adapts dynamically
    max_loss_in_20: int = 1              # hard budget: at most 1 loss per rolling 20

    # --- Session filter (GMT) ---
    trade_hours_gmt: tuple = ((8, 16),)  # London + London/NY window
    block_news_minutes: int = 10         # no trades around high-impact events

    # --- Voting ---
    vote_min_indicators: int = 3         # fewer active votes => block
    vote_margin: float = 0.15            # min normalized margin to confirm majority
    vote_abstain_noise: float = 0.30     # votes below this strength abstain

    # --- Model ---
    model_type: str = "logreg"           # implemented model
    retrain_every_minutes: int = 60      # continuous retraining cadence
    holdout_ratio: float = 0.25
    train_min_samples: int = 500

    # --- Storage ---
    db_path: str = "ryuuk.db"            # SQLite fallback (offline/demo)
    supabase_db_url: str = field(default="", repr=False)            # Postgres connection string (primary DB)
    supabase_project_ref: str = ""

    # --- Alerts ---
    telegram_bot_token: str = field(default="", repr=False)
    telegram_chat_id: str = ""

    # --- Binary options math ---
    payout_percent: float = 80.0

    # --- Paper control room (no real order placement) ---
    telegram_owner_id: str = ""
    paper_timeframe: str = "1m"
    signal_interval_seconds: int = 300
    session_trade_target: int = 20
    state_dir: str = ".ryuuk"
    shadow_min_samples: int = 100
    validation_min_samples: int = 100
    news_max_age_seconds: int = 1800

    # --- Maintenance ---
    candle_retention_days: int = 120    # prune older candles automatically
    dashboard_port: int = 8787

    def __post_init__(self):
        env = os.environ.get("RYUUK_ENV_FILE", ".env")
        if os.path.exists(env):
            try:
                from dotenv import load_dotenv
                load_dotenv(env)
            except Exception:
                pass
        self.twelvedata_api_key = os.environ.get("TWELVEDATA_API_KEY", self.twelvedata_api_key)
        self.telegram_bot_token = os.environ.get("TELEGRAM_BOT_TOKEN", self.telegram_bot_token)
        self.telegram_chat_id = os.environ.get("TELEGRAM_CHAT_ID", self.telegram_chat_id)
        self.payout_percent = float(os.environ.get("PAYOUT_PERCENT", self.payout_percent))
        self.db_path = os.environ.get("RYUUK_DB", self.db_path)
        self.supabase_db_url = os.environ.get("SUPABASE_DB_URL", self.supabase_db_url)
        self.supabase_project_ref = os.environ.get("SUPABASE_PROJECT_REF", self.supabase_project_ref)
        self.telegram_owner_id = str(os.environ.get("TELEGRAM_OWNER_ID", self.telegram_owner_id))
        self.telegram_chat_id = str(self.telegram_chat_id)
        self.paper_timeframe = os.environ.get("PAPER_TIMEFRAME", self.paper_timeframe)
        self.state_dir = os.environ.get("RYUUK_STATE_DIR", self.state_dir)
        if self.signal_interval_seconds % 60:
            raise ValueError("signal_interval_seconds must be a whole number of minutes")
        if self.paper_timeframe not in ("1m", "3m"):
            raise ValueError("PAPER_TIMEFRAME must be 1m or 3m")
        if self.pair != "EUR/USD":
            raise ValueError("This bot is configured for EUR/USD only")
        if not 0 < self.holdout_ratio < 0.5:
            raise ValueError("holdout_ratio must be between 0 and 0.5")
        if not 0 < self.payout_percent <= 100:
            raise ValueError("PAYOUT_PERCENT must be between 0 and 100")
        if min(self.signal_interval_seconds, self.session_trade_target,
               self.retrain_every_minutes, self.shadow_min_samples,
               self.validation_min_samples) <= 0:
            raise ValueError("Intervals and sample counts must be positive")
        if not self.twelvedata_api_key:
            self.use_demo_data = True


_cfg: Config | None = None


def get_config() -> Config:
    global _cfg
    if _cfg is None:
        merged = _load_yaml("config.yaml")
        _cfg = Config(**{k: v for k, v in merged.items() if k in Config.__dataclass_fields__})
    return _cfg
