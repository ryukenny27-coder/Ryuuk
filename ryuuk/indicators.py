"""All trading methods as non-lagging voting indicators.

Each indicator looks at the most recent completed candle(s) plus the CURRENT
forming candle's real-time read — no slow/lagging averages. Every indicator
returns a Vote: direction (+1 long / -1 short / 0 abstain) and strength [0,1].

Methods included:
  trend, momentum, mean reversion, breakout, volatility, scalping (impulse)
"""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class Vote:
    name: str
    direction: int          # +1 long, -1 short, 0 abstain
    strength: float         # 0..1
    weight: float = 1.0     # backtest-derived performance weight (set by trainer)


def _body_ratio(o: float, h: float, l: float, c: float) -> float:
    rng = (h - l) or 1e-9
    return (c - o) / rng


def _rng(h: float, l: float) -> float:
    return (h - l) or 1e-9


class IndicatorBase:
    name = "base"

    def vote(self, ctx: dict) -> Vote:  # pragma: no cover
        raise NotImplementedError


class TrendIndicator(IndicatorBase):
    """Pull/structural trend — price position within the recent swing range,
    plus consecutive directional candle closes. Reacts to current price."""

    name = "trend"

    def vote(self, ctx: dict) -> Vote:
        closes = ctx["closes"]
        hi = ctx["recent_high"]
        lo = ctx["recent_low"]
        pos = (closes[-1] - lo) / (hi - lo or 1e-9)  # 0..1 position in range
        ups = sum(1 for i in range(1, min(4, len(closes))) if closes[-i] > closes[-i - 1])
        score = (pos - 0.5) * 0.7 + (ups / 3 - 0.5) * 0.3
        strength = abs(score)
        return Vote(self.name, 1 if score > 0 else -1 if score < 0 else 0,
                    min(strength * 1.6, 1.0))


class MomentumIndicator(IndicatorBase):
    """Current-candle impulse + RSI-like momentum on the forming candle."""

    name = "momentum"

    def vote(self, ctx: dict) -> Vote:
        o, h, l, c = ctx["o"], ctx["h"], ctx["l"], ctx["c"]
        body = _body_ratio(o, h, l, c)
        closes = ctx["closes"]
        gains = sum(1 for i in range(1, min(6, len(closes))) if closes[-i] >= closes[-i - 1])
        mom = body * 0.7 + (gains / 5 - 0.5) * 0.3
        strength = abs(mom)
        return Vote(self.name, 1 if mom > 0 else -1 if mom < 0 else 0,
                    min(strength * 1.8, 1.0))


class MeanReversionIndicator(IndicatorBase):
    """Fade extremes: when price is stretched beyond the recent mean range."""

    name = "mean_reversion"

    def vote(self, ctx: dict) -> Vote:
        closes = ctx["closes"]
        recent = closes[-12:]
        mean = sum(recent) / len(recent)
        sd = (sum((x - mean) ** 2 for x in recent) / len(recent)) ** 0.5 or 1e-9
        z = (ctx["c"] - mean) / sd
        if abs(z) < 1.0:
            return Vote(self.name, 0, 0.0)
        strength = min(abs(z) / 2.5, 1.0)
        # fade the extreme: price above mean => short
        return Vote(self.name, -1 if z > 0 else 1, strength)


class BreakoutIndicator(IndicatorBase):
    """Current candle closing beyond the prior N-candle range."""

    name = "breakout"

    def vote(self, ctx: dict) -> Vote:
        prev_hi = ctx["prev_high"]
        prev_lo = ctx["prev_low"]
        c, h, l = ctx["c"], ctx["h"], ctx["l"]
        rng = _rng(prev_hi, prev_lo)
        up_break = (c - prev_hi) / rng
        dn_break = (prev_lo - c) / rng
        if up_break > 0.2:
            return Vote(self.name, 1, min(up_break * 2, 1.0))
        if dn_break > 0.2:
            return Vote(self.name, -1, min(dn_break * 2, 1.0))
        return Vote(self.name, 0, 0.0)


class VolatilityIndicator(IndicatorBase):
    """Volatility-expansion filter: trades only when the current range expands
    beyond recent average — and votes with the expansion direction."""

    name = "volatility"

    def vote(self, ctx: dict) -> Vote:
        ranges = ctx["ranges"]
        recent = ranges[-12:]
        avg = sum(recent) / len(recent) or 1e-9
        cur = ranges[-1]
        expansion = cur / avg
        if expansion < 1.15:
            return Vote(self.name, 0, 0.0)
        o, c = ctx["o"], ctx["c"]
        strength = min((expansion - 1.15) * 2, 1.0)
        return Vote(self.name, 1 if c > o else -1, strength * 0.8)


class ScalpingIndicator(IndicatorBase):
    """Scalping impulse: body direction + wick rejection on the forming candle,
    plus micro-momentum alignment. Fastest, most current-candle-reactive vote."""

    name = "scalping"

    def vote(self, ctx: dict) -> Vote:
        o, h, l, c = ctx["o"], ctx["h"], ctx["l"], ctx["c"]
        body = c - o
        upper_wick = h - max(o, c)
        lower_wick = min(o, c) - l
        score = body / ((h - l) or 1e-9) * 0.6
        score += (lower_wick - upper_wick) / ((h - l) or 1e-9) * 0.4
        strength = abs(score)
        if strength < 0.25:
            return Vote(self.name, 0, 0.0)
        return Vote(self.name, 1 if score > 0 else -1, min(strength * 1.5, 1.0))


def all_indicators() -> list[IndicatorBase]:
    return [
        TrendIndicator(),
        MomentumIndicator(),
        MeanReversionIndicator(),
        BreakoutIndicator(),
        VolatilityIndicator(),
        ScalpingIndicator(),
    ]
