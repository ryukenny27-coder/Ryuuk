"""Market regime detection — the bot's 'adapt to any situation' core.

Detects regime from the most recent candles: trending, ranging, volatile, dead.
The regime feeds dynamic thresholds and strategy re-weighting.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Regime:
    name: str
    trend_strength: float   # -1..1
    volatility_ratio: float
    confidence: float


def detect_regime(candles: list[dict]) -> Regime:
    if len(candles) < 30:
        return Regime("unknown", 0.0, 1.0, 0.0)

    closes = [c["close"] for c in candles]
    ranges = [c["high"] - c["low"] for c in candles]

    # --- volatility ratio: current range vs recent average ---
    avg_range = sum(ranges[-30:]) / len(ranges[-30:]) or 1e-9
    vol_ratio = ranges[-1] / avg_range

    # --- trend strength: linear-regression slope normalized by price ---
    n = min(30, len(closes))
    xs = list(range(n))
    xm = sum(xs) / n
    ym = sum(closes[-n:]) / n
    cov = sum((xs[i] - xm) * (closes[-n + i] - ym) for i in range(n))
    var = sum((x - xm) ** 2 for x in xs) or 1e-9
    slope = cov / var
    price = closes[-1] or 1e-9
    trend = max(-1.0, min(1.0, slope / price * n * 50))

    if vol_ratio >= 2.0:
        name = "volatile"
    elif abs(trend) >= 0.45:
        name = "trending"
    elif vol_ratio <= 0.6:
        name = "dead"
    else:
        name = "ranging"

    return Regime(name, trend, vol_ratio, 1.0)


def regime_adjustments(regime: Regime, base_threshold: float) -> dict:
    """Dynamic adjustments per regime — thresholds and weights shift automatically."""
    if regime.name == "volatile":
        return {"confidence_threshold": min(base_threshold + 0.05, 0.92),
                "trend_weight": 1.3, "mean_reversion_weight": 0.6,
                "scalping_weight": 1.2}
    if regime.name == "trending":
        return {"confidence_threshold": base_threshold,
                "trend_weight": 1.3, "momentum_weight": 1.2,
                "mean_reversion_weight": 0.4, "breakout_weight": 1.1}
    if regime.name == "ranging":
        return {"confidence_threshold": base_threshold + 0.03,
                "trend_weight": 0.6, "mean_reversion_weight": 1.4,
                "breakout_weight": 0.6, "scalping_weight": 1.1}
    # dead market — stand down
    return {"confidence_threshold": 0.99,
            "trend_weight": 0.5, "mean_reversion_weight": 0.5,
            "breakout_weight": 0.4, "scalping_weight": 0.5}
