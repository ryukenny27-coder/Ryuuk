"""Data layer: Twelve Data REST + WebSocket streaming, with a demo fallback.

Live path:  WebSocket for real-time candles (zero polling lag), REST for history.
Demo path:  deterministic synthetic EUR/USD generator so everything runs without an API key.
"""
from __future__ import annotations

import asyncio
import json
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
    """Parse a Twelve Data timestamp (epoch int/float or 'YYYY-MM-DD HH:MM:SS') to epoch seconds."""
    if value is None:
        return 0
    if isinstance(value, (int, float)):
        return int(value)
    s = str(value).strip()
    try:
        return int(float(s))
    except ValueError:
        pass
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%dT%H:%M"):
        try:
            return int(datetime.strptime(s, fmt).replace(tzinfo=timezone.utc).timestamp())
        except ValueError:
            continue
    return 0


class TwelveDataClient:
    BASE = "https://api.twelvedata.com"

    def __init__(self, api_key: str, pair: str = "EUR/USD"):
        self.api_key = api_key
        self.pair = pair

    def _symbol(self) -> str:
        return self.pair.replace("/", "")  # EURUSD for Twelve Data

    # ---- REST: history ----
    def fetch_history(self, timeframe: str, limit: int = 1500) -> list[Candle]:
        import requests
        params = {
            "symbol": self._symbol(),
            "interval": timeframe,
            "outputsize": limit,
            "apikey": self.api_key,
        }
        r = requests.get(f"{self.BASE}/time_series", params=params, timeout=15)
        r.raise_for_status()
        data = r.json().get("values", [])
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

    # ---- REST: economic calendar (high-impact events for news filtering) ----
    def fetch_calendar(self) -> list[dict]:
        import requests
        params = {"apikey": self.api_key}
        r = requests.get(f"{self.BASE}/economic_calendar", params=params, timeout=15)
        r.raise_for_status()
        events = r.json().get("events", [])
        return [
            {"ts": parse_ts(e.get("time")), "importance": e.get("importance", ""),
             "title": e.get("title", "")}
            for e in events
        ]

    # ---- WebSocket: live candle stream (auto-reconnecting) ----
    async def stream(self, timeframes: tuple, on_candle):
        import websockets

        async def _listen(tf: str):
            url = (
                f"wss://ws.twelvedata.com/v1/quotes?symbol={self._symbol()}"
                f"&interval={tf}&apikey={self.api_key}"
            )
            while True:
                try:
                    async with websockets.connect(url, ping_interval=20) as ws:
                        while True:
                            msg = await ws.recv()
                            try:
                                payload = json.loads(msg)
                                for item in payload.get("data", []):
                                    c = Candle(
                                        ts=parse_ts(item.get("datetime")),
                                        open=float(item["open"]), high=float(item["high"]),
                                        low=float(item["low"]), close=float(item["close"]),
                                        volume=float(item.get("volume", 0) or 0),
                                    )
                                    await on_candle(c, tf)
                            except (json.JSONDecodeError, KeyError, ValueError):
                                continue
                except Exception as e:
                    log_err = f"ws {tf}: {e}; reconnecting in 5s"
                    import logging
                    logging.getLogger("ryuuk.data").warning(log_err)
                    await asyncio.sleep(5)

        await asyncio.gather(*(_listen(tf) for tf in timeframes))


class DemoDataSource:
    """Synthetic EUR/USD generator — smooth-trending + mean-reverting noise.

    Lets the full pipeline run end-to-end with zero setup. Not real market data.
    """

    def __init__(self, pair: str = "EUR/USD", seed: int = 42):
        self.pair = pair
        self.seed = seed
        self.rng = random.Random(seed)
        self.price = 1.0850
        self.trend = 0.0

    def _next(self) -> Candle:
        self.trend += self.rng.gauss(0, 0.00002)
        self.trend = max(-0.0003, min(0.0003, self.trend))
        drift = self.trend + self.rng.gauss(0, 0.00004)
        open_ = self.price
        close = max(0.5, open_ + drift)
        span = abs(drift) * self.rng.uniform(1.2, 2.5)
        high = max(open_, close) + span * self.rng.uniform(0.2, 1.0)
        low = min(open_, close) - span * self.rng.uniform(0.2, 1.0)
        self.price = close
        return Candle(
            ts=int(time.time()), open=open_, high=high, low=low,
            close=close, volume=self.rng.uniform(100, 900),
        )

    def fetch_history(self, timeframe: str, limit: int = 1500) -> list[Candle]:
        candles = []
        step = 60 if timeframe == "1m" else 180
        now = int(time.time())
        # reset generator so every call returns the same deterministic series
        self.rng = random.Random(self.seed)
        self.trend = 0.0
        self.price = 1.0850
        for i in range(limit):
            c = self._next()
            c.ts = now - (limit - i) * step
            candles.append(c)
        self.price = candles[-1].close
        return candles

    def fetch_calendar(self) -> list[dict]:
        return []  # demo mode has no news events

    def stream(self, timeframes: tuple, on_candle):
        async def _run():
            while True:
                c = self._next()
                for tf in timeframes:
                    await on_candle(Candle(ts=c.ts, open=c.open, high=c.high, low=c.low,
                                           close=c.close, volume=c.volume), tf)
                await asyncio.sleep(1 if len(timeframes) == 1 else 3)
        return _run()


def get_source(cfg) -> TwelveDataClient | DemoDataSource:
    if cfg.use_demo_data:
        return DemoDataSource(cfg.pair)
    return TwelveDataClient(cfg.twelvedata_api_key, cfg.pair)
