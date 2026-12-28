"""News filter — hard rule: no trades near high-impact economic releases.

Blocks trades within `block_news_minutes` before and after any high-impact
calendar event. The calendar is fetched from Twelve Data and refreshed on
schedule; in demo mode there are no events, so nothing is blocked.
"""
from __future__ import annotations

import logging
import threading
import time

log = logging.getLogger("ryuuk.news")


class NewsFilter:
    def __init__(self, source, block_minutes: int = 10):
        self.source = source
        self.block_minutes = block_minutes
        self._ranges: list[tuple[int, int]] = []
        self._lock = threading.Lock()

    def refresh(self) -> int:
        """Re-fetch the calendar and rebuild blocked windows."""
        try:
            events = self.source.fetch_calendar()
        except Exception as e:
            log.warning("calendar fetch failed: %s", e)
            return len(self._ranges)

        now = int(time.time())
        ranges = []
        for ev in events:
            ts = ev.get("ts", 0)
            if not ts or abs(ts - now) > 3 * 86400:  # only near-term events
                continue
            if ev.get("importance") == "high":
                ranges.append((ts - self.block_minutes * 60,
                               ts + self.block_minutes * 60))
        with self._lock:
            self._ranges = sorted(ranges)
        log.info("news filter: %d high-impact windows active", len(ranges))
        return len(ranges)

    def blocked(self, ts: int | None = None) -> bool:
        ts = ts or int(time.time())
        with self._lock:
            for start, end in self._ranges:
                if start <= ts <= end:
                    return True
        return False

    def next_block_in(self) -> int:
        """Seconds until the next blocked window (0 if currently blocked)."""
        now = int(time.time())
        with self._lock:
            for start, end in self._ranges:
                if now <= end:
                    return max(0, start - now)
        return -1  # nothing upcoming
