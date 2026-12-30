"""Read-only connection report. Does not open a DB, poll Telegram, or print keys."""
import time

from .calendar_feed import CalendarFeedError
from .data import candle_timing
from .news import NewsFilter


def connection_report(source, cfg):
    mode = 'DEMO / synthetic' if cfg.use_demo_data else 'LIVE DATA / paper only'
    lines = [f'Mode: {mode}']
    step = 60 if cfg.paper_timeframe == '1m' else 180
    try:
        candles = source.fetch_history(cfg.paper_timeframe, limit=3)
        timing = candle_timing(candles, step)
        if timing['available']:
            lines.append('Latest completed candle opened: ' + time.strftime(
                '%Y-%m-%d %H:%M:%S UTC', time.gmtime(timing['latest_ts'])))
            lines.append(f"Open age: {timing['open_age']}s; close age: {timing['close_age']}s")
            lines.append('Price feed: ' + ('current interval' if timing['current'] else 'delayed / market closed'))
            lines.append('Entry freshness (max 30s after close): ' + ('PASS' if timing['entry_fresh'] else 'BLOCKED'))
        else:
            lines.append('Prices: no valid completed candles — BLOCKED')
    except Exception as exc:
        code = getattr(getattr(exc, 'response', None), 'status_code', None)
        status = f'; HTTP {code}' if isinstance(code, int) else ''
        lines.append(f'Prices unavailable ({type(exc).__name__}{status}); no credentials displayed')
    news = NewsFilter(source, cfg.block_news_minutes)
    news.max_age_seconds = cfg.news_max_age_seconds
    try:
        news.refresh()
        if news.available:
            lines.append('News: ' + ('scheduled-event/holiday block active' if news.blocked() else 'calendar available'))
            if news.coverage_end:
                lines.append('Calendar coverage ends: ' + time.strftime(
                    '%Y-%m-%d %H:%M:%S UTC', time.gmtime(news.coverage_end)))
        else:
            lines.append('News: BLOCKED — ' + news.last_error)
    except CalendarFeedError as exc:
        lines.append('News: BLOCKED — ' + str(exc))
    except Exception as exc:
        lines.append(f'News: BLOCKED ({type(exc).__name__})')
    lines.append('No safety gates changed. Live checks consume market API credits; no paper trades created.')
    return '\n'.join(lines)
