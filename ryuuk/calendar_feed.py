"""Public Forex Factory/Fair Economy weekly JSON feed (no market API key).

This is a third-party scheduled-events source, not a complete news service.
Coverage is inferred from the publisher's `thisweek` contract and event dates.
Do not treat an empty, old-week or unparseable response as 'no news'.
"""
from dataclasses import dataclass
from datetime import datetime, timedelta
import threading
import time

import requests

CALENDAR_URL = 'https://nfs.faireconomy.media/ff_calendar_thisweek.json'


class CalendarFeedError(RuntimeError):
    """Message contains a controlled reason only, never response bodies or URLs."""


@dataclass(frozen=True)
class CalendarSnapshot:
    events: list
    coverage_start: int
    coverage_end: int
    fetched_at: int

    def validate(self, now):
        if not self.coverage_start <= now < self.coverage_end:
            raise CalendarFeedError('Calendar does not cover the current week')
        if not 0 <= now - self.fetched_at <= 1800:
            raise CalendarFeedError('Calendar cache is stale')
        return self


def parse_calendar(payload, now):
    if not isinstance(payload, list) or not payload:
        raise CalendarFeedError('Calendar response is empty or has an unknown format')
    events, weeks, starts, ends = [], set(), [], []
    known_impacts = {'high', 'medium', 'low', 'holiday', 'non-economic'}
    for row in payload:
        if not isinstance(row, dict):
            raise CalendarFeedError('Malformed calendar event')
        try:
            date = datetime.fromisoformat(row['date'].replace('Z', '+00:00'))
            currency = row['country'].strip().upper()
            impact = row['impact'].strip().lower()
        except (KeyError, TypeError, ValueError, AttributeError):
            raise CalendarFeedError('Calendar event has no usable date/currency/impact') from None
        if len(currency) != 3 or not currency.isascii() or not currency.isalpha():
            raise CalendarFeedError('Calendar currency is unknown')
        if date.tzinfo is None or date.utcoffset() is None or impact not in known_impacts:
            raise CalendarFeedError('Calendar timezone or impact is unknown')
        sunday = date.date() - timedelta(days=(date.weekday() + 1) % 7)
        weeks.add(sunday)
        start = datetime.combine(sunday, datetime.min.time(), tzinfo=date.tzinfo)
        starts.append(int(start.timestamp()))
        ends.append(int((start + timedelta(days=7)).timestamp()))
        if currency not in ('EUR', 'USD', 'ALL') or impact not in ('high', 'holiday'):
            continue
        if not isinstance(row.get('title'), str) or not row['title'].strip():
            raise CalendarFeedError('Relevant calendar event has no title')
        event = dict(ts=int(date.timestamp()), importance='high', title=row['title'], currency=currency)
        if impact == 'holiday':
            # A date-only holiday must not be reduced to a ten-minute midnight window.
            day_start = date.replace(hour=0, minute=0, second=0, microsecond=0)
            event.update(block_start=int(day_start.timestamp()),
                         block_end=int((day_start + timedelta(days=1)).timestamp()))
        events.append(event)
    if len(weeks) != 1:
        raise CalendarFeedError('Calendar contains mixed weeks')
    # Intersect offset-derived bounds conservatively around DST transitions.
    return CalendarSnapshot(events, max(starts), min(ends), int(now)).validate(now)


class WeeklyCalendar:
    """Bounded requests, fifteen-minute cache and failure/429 backoff."""
    def __init__(self):
        self.snapshot = None
        self._lock = threading.Lock()
        self._next_attempt = 0.
        self._failure = ''

    def fetch(self):
        with self._lock:
            now, monotonic = int(time.time()), time.monotonic()
            if monotonic < self._next_attempt:
                if self._failure:
                    raise CalendarFeedError(self._failure)
                return self.snapshot.validate(now)
            self._next_attempt = monotonic + 900
            try:
                # Deliberately no Twelve Data key or other credentials in this request.
                response = requests.get(CALENDAR_URL, timeout=15,
                                        headers={'Accept': 'application/json', 'User-Agent': 'Ryuuk/1.0'})
                if response.status_code == 429:
                    try:
                        retry = int(response.headers.get('Retry-After', 900))
                    except (ValueError, TypeError):
                        retry = 900
                    self._next_attempt = monotonic + max(900, min(3600, retry))
                if response.status_code != 200:
                    raise CalendarFeedError(f'Calendar HTTP {int(response.status_code)}; retry later')
                self.snapshot = parse_calendar(response.json(), now)
                self._failure = ''
                return self.snapshot
            except CalendarFeedError as exc:
                self._failure = str(exc)
                raise
            except Exception as exc:
                self._failure = f'Calendar request failed ({type(exc).__name__})'
                raise CalendarFeedError(self._failure) from None
