"""Forward testing: live paper trading on unseen data before promotion.

Runs alongside the live loop. Every live signal is settled when the candle
closes, results are stored, and rolling win rate is tracked. Settlement is
idempotent — a signal is settled at most once, even across restarts.
"""
from __future__ import annotations

from .config import get_config


class ForwardTester:
    def __init__(self, db, alerter=None):
        self.cfg = get_config()
        self.db = db
        self.alerter = alerter

    def settle_signal(self, signal_id: int, candles_after: list[dict]) -> dict | None:
        """Settle a live signal: check the candle that closed after entry."""
        if not candles_after:
            return None
        if self.db.has_trade_for_signal(signal_id):
            return None  # already settled — idempotent across restarts
        sig = self.db.get_signal_by_id(signal_id)
        if not sig:
            return None

        last = candles_after[-1]
        actual = 1 if last["close"] > last["open"] else -1
        # signal direction may be stored as int (+1/-1) or string ("LONG"/"SHORT")
        raw = sig["direction"]
        direction = 1 if raw in (1, "1", "LONG", "long") else -1
        won = (direction == actual)
        stake = 1.0
        pnl = stake * self.cfg.payout_percent / 100.0 if won else -stake
        trade = {
            "signal_id": signal_id, "ts": last["ts"], "pair": self.cfg.pair,
            "direction": "LONG" if direction > 0 else "SHORT",
            "stake": stake, "payout": self.cfg.payout_percent,
            "result": "win" if won else "loss", "pnl": pnl,
            "entry": last["open"], "exit": last["close"],
        }
        self.db.save_trade(trade)
        recent = self.db.recent_trades(self.cfg.pair)
        wins = sum(1 for t in recent if t["result"] == "win")
        self.db.log_metrics(
            "forward", len(recent), wins, len(recent) - wins, pnl,
        )
        return trade
