"""Backtesting engine — replays historical 1m/3m candles through the full pipeline.

No look-ahead: at each candle t, features/votes use only candles up to t.
Binary-option settlement: win if next candle closes in predicted direction,
payout = payout_percent, stake = 1 unit.
"""
from __future__ import annotations

from .predictor import Predictor


def backtest(predictor: Predictor, candles: list[dict], timeframe: str,
             payout_percent: float | None = None) -> dict:
    cfg = predictor.cfg
    # session filtering, live loss budget and daily cap are live-trading rules;
    # backtests replay the full day freely
    predictor.respect_session = False
    predictor.respect_budget = False
    predictor.respect_cap = False
    payout_percent = payout_percent if payout_percent is not None else cfg.payout_percent

    trades = []
    signals = 0
    for i in range(35, len(candles) - 1):
        window = candles[: i + 1]
        sig = predictor.predict(window, timeframe)
        if sig is None:
            continue
        signals += 1
        # settle on next completed candle
        nxt = candles[i + 1]
        actual = 1 if nxt["close"] > nxt["open"] else -1
        won = (sig.direction == actual)
        stake = 1.0
        pnl = stake * payout_percent / 100.0 if won else -stake
        trades.append({
            "ts": nxt["ts"],  # historical candle timestamp, not wall-clock time
            "direction": sig.direction, "result": "win" if won else "loss",
            "pnl": pnl, "entry": sig.entry,
        })

    wins = sum(1 for t in trades if t["result"] == "win")
    losses = len(trades) - wins
    expectancy = sum(t["pnl"] for t in trades) / len(trades) if trades else 0.0
    result = {
        "phase": "backtest", "timeframe": timeframe,
        "signals": signals, "trades": len(trades), "wins": wins, "losses": losses,
        "win_rate": round(wins / len(trades), 4) if trades else 0.0,
        "expectancy": round(expectancy, 4),
    }
    predictor.db.log_metrics("backtest", len(trades), wins, losses, expectancy, result)
    return result
