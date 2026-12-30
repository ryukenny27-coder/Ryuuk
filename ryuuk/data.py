"""Data layer: completed Twelve Data REST candles, or explicit synthetic mode.

Live path: REST polling of completed candles and historical data.
Demo path:  deterministic synthetic EUR/USD generator so everything runs without an API key.
"""
from __future__ import annotations

import asyncio
import random
import time
from dataclasses import dataclass
from datetime import datetime, timezone


@dataclass
class Candle:
    ts: int
    open: float
    high: float
    low: float
    close: float
    volume: float


def parse_ts(value) -> int:
    """Epoch or ISO-8601 time. Naive Twelve Data timestamps are requested in UTC."""
    if value is None or isinstance(value, bool):
        return 0
    s = str(value).strip()
    try:
        return int(float(s))
    except (ValueError, OverflowError):
        pass
    try:
        date = datetime.fromisoformat(s.replace('Z', '+00:00'))
        if date.tzinfo is None:
            date = date.replace(tzinfo=timezone.utc)
        return int(date.timestamp())
    except (ValueError, OverflowError, OSError):
        return 0


class TwelveDataClient:
    BASE = "https://api.twelvedata.com"

    def __init__(self, api_key: str, pair: str = "EUR/USD"):
        self.api_key = api_key
        self.pair = pair
        from .calendar_feed import WeeklyCalendar
        self.calendar = WeeklyCalendar()

    def _symbol(self) -> str:
        return self.pair  # canonical Twelve Data forex symbol: EUR/USD

    # ---- REST: history ----
    def fetch_history(self, timeframe: str, limit: int = 1500) -> list[Candle]:
        import requests
        params = {
            "symbol": self._symbol(),
            "interval": {"1m": "1min", "3m": "3min"}[timeframe],
            "timezone": "UTC",
            "outputsize": limit,
            "apikey": self.api_key,
        }
        r = requests.get(f"{self.BASE}/time_series", params=params, timeout=15)
        r.raise_for_status()
        payload = r.json()
        if not isinstance(payload, dict) or not isinstance(payload.get("values"), list):
            raise ValueError("Market provider returned no valid candles; check API plan/key")
        data = payload["values"]
        candles = []
        for v in data:
            candles.append(Candle(
                ts=parse_ts(v["datetime"]),
                open=float(v["open"]), high=float(v["high"]),
                low=float(v["low"]), close=float(v["close"]),
                volume=float(v.get("volume", 0) or 0),
            ))
        candles.sort(key=lambda c: c.ts)
        return candles

    def fetch_calendar(self) -> list[dict]:
        """Separate public weekly calendar; never call the invalid market API route."""
        return self.calendar.fetch().events

    async def stream(self, timeframes: tuple, on_candle):
        """Poll completed REST candles. Never treat quote ticks as finished OHLC."""
        seen = {tf: 0 for tf in timeframes}
        while True:
            for tf in timeframes:
                step = 60 if tf == "1m" else 180
                candles = await asyncio.to_thread(self.fetch_history, tf, 100)
                for candle in completed_candles(candles, step):
                    if candle.ts > seen[tf]:
                        seen[tf] = candle.ts
                        await on_candle(candle, tf)
            await asyncio.sleep(60 - time.time() % 60 + 2)


class DemoDataSource:
    """Synthetic EUR/USD generator — smooth-trending + mean-reverting noise.

    Lets the full pipeline run end-to-end with zero setup. Not real market data.
    """

    def __init__(self, pair: str = "EUR/USD", seed: int = 42):
        self.pair = pair
        self.seed = seed
    def fetch_history(self, timeframe: str, limit: int = 1500) -> list[Candle]:
        import math
        step = 60 if timeframe == "1m" else 180
        end = int(time.time()) // step * step
        def price(ts):
            rng = random.Random(f"{self.seed}:{ts}:{step}")
            return 1.085 + .001 * math.sin(ts / 3600) + rng.gauss(0, .00004)
        candles = []
        for ts in range(end - max(0, limit) * step, end, step):
            o, c = price(ts), price(ts + step)
            wiggle = random.Random(f"wick:{self.seed}:{ts}:{step}").uniform(.00001, .00008)
            candles.append(Candle(ts, o, max(o, c) + wiggle, min(o, c) - wiggle, c, 100.))
        return candles

    def fetch_calendar(self) -> list[dict]:
        return []

    async def stream(self, timeframes: tuple, on_candle):
        while True:
            for tf in timeframes:
                candles = self.fetch_history(tf, 1)
                if candles:
                    await on_candle(candles[-1], tf)
            await asyncio.sleep(60 - time.time() % 60 + 2)


def completed_candles(candles, step, now=None):
    """Validate OHLC and discard forming candles, duplicates and bad timestamps."""
    import math
    now = int(time.time()) if now is None else now
    rows = {}
    for c in candles:
        if (c.ts <= 0 or c.ts % step or c.ts + step > now
                or not all(math.isfinite(v) and v > 0 for v in (c.open, c.high, c.low, c.close))
                or c.high < max(c.open, c.close) or c.low > min(c.open, c.close)
                or c.low > c.high):
            continue
        rows[c.ts] = c
    return [rows[ts] for ts in sorted(rows)]


def get_source(cfg) -> TwelveDataClient | DemoDataSource:
    if cfg.use_demo_data:
        return DemoDataSource(cfg.pair)
    return TwelveDataClient(cfg.twelvedata_api_key, cfg.pair)


def candle_timing(candles, step, now=None):
    """Separate candle OPEN age from CLOSE age and the current entry window."""
    now = int(time.time()) if now is None else int(now)
    completed = completed_candles(candles, step, now)
    if not completed:
        return {'available': False, 'current': False, 'entry_fresh': False,
                'open_age': None, 'close_age': None, 'latest_ts': None}
    latest = completed[-1].ts
    close_age = now - latest - step
    return {'available': True, 'current': latest == (now // step - 1) * step,
            'entry_fresh': 0 <= close_age <= 30, 'open_age': now - latest,
            'close_age': close_age, 'latest_ts': latest}
