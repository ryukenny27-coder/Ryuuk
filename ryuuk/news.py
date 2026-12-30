"""News gate: unavailable, malformed or stale calendar blocks new paper signals."""
import logging
import threading
import time

log = logging.getLogger('ryuuk.news')


class NewsFilter:
    def __init__(self, source, block_minutes=10):
        self.source, self.block_minutes = source, block_minutes
        self._ranges = []
        self._lock = threading.Lock()
        self.last_success = 0
        self.available = False
        self.max_age_seconds = 1800
        self.last_error = ''
        self.coverage_start = None
        self.coverage_end = None

    def refresh(self):
        now = int(time.time())
        try:
            events = self.source.fetch_calendar()
            if not isinstance(events, list):
                raise ValueError('Invalid calendar')
            calendar = getattr(self.source, 'calendar', None)
            snapshot = calendar.snapshot if calendar else None
            coverage_start = snapshot.coverage_start if snapshot else None
            coverage_end = snapshot.coverage_end if snapshot else None
            fetched_at = snapshot.fetched_at if snapshot else now
            if snapshot:
                snapshot.validate(now)
            ranges = []
            for event in events:
                ts = event.get('ts', 0)
                importance = str(event.get('importance', '')).lower()
                if not isinstance(ts, (int, float)) or ts <= 0 or importance not in ('low', 'medium', 'moderate', 'high', '1', '2', '3'):
                    raise ValueError('Unknown calendar schema')
                if importance in ('high', '3') and abs(ts-now) <= 3*86400:
                    start = event.get('block_start', ts-self.block_minutes*60)
                    end = event.get('block_end', ts+self.block_minutes*60)
                    if not isinstance(start, (int, float)) or not isinstance(end, (int, float)) or start >= end:
                        raise ValueError('Invalid news block interval')
                    ranges.append((start, end))
        except Exception as exc:
            with self._lock:
                self.available = False
                from .calendar_feed import CalendarFeedError
                self.last_error = str(exc) if isinstance(exc, CalendarFeedError) else type(exc).__name__
            log.warning('Calendar unavailable (%s); new signals blocked', type(exc).__name__)
            return len(self._ranges)
        with self._lock:
            self._ranges = sorted(ranges)
            self.last_success, self.available = fetched_at, True
            self.coverage_start, self.coverage_end = coverage_start, coverage_end
            self.last_error = ''
        return len(ranges)

    def blocked(self, ts=None):
        ts = int(time.time()) if ts is None else ts
        with self._lock:
            if not self.available or not 0 <= ts-self.last_success <= self.max_age_seconds:
                return True
            if self.coverage_start is not None and not self.coverage_start <= ts < self.coverage_end:
                return True
            return any(start <= ts <= end for start, end in self._ranges)

    def next_block_in(self):
        now = int(time.time())
        with self._lock:
            for start, end in self._ranges:
                if now <= end:
                    return max(0, start-now)
        return -1
