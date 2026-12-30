"""One paper trade at a time; durable sessions and notification outbox.

The service is a single writer. All methods run on the asyncio event-loop thread.
Only data fetching, training and Telegram HTTP requests run in worker threads.
"""
from dataclasses import asdict
import time
import math
from uuid import uuid4

from .settlement import paper_result


def initial_state():
    return dict(version=1, active=False, session_id='', completed=0, wins=0, losses=0,
                avoids=0, pending=None, outbox=[], last_slot=-1, offset=0, profile={},
                last_error='', last_data_ts=0)


class PaperEngine:
    def __init__(self, db, predictor, cfg):
        self.db, self.predictor, self.cfg = db, predictor, cfg
        self.storage_fault = False
        self.state = db.load_paper_state() or initial_state()
        identity = {'mode': 'demo' if cfg.use_demo_data else 'live', 'timeframe': cfg.paper_timeframe}
        if self.state.get('identity', identity) != identity:
            raise ValueError('Data mode/timeframe changed: use a separate database to avoid mixing paper records')
        self.state['identity'] = identity
        if self.state.get('version') != 1:
            raise ValueError('Unsupported paper state version; manual review required')
        self.step = 60 if cfg.paper_timeframe == '1m' else 180
        self.cadence = math.lcm(cfg.signal_interval_seconds, self.step)

    def save(self, **kwargs):
        if self.storage_fault:
            raise RuntimeError('Storage recovery uncertain; restart after checking the database')
        try:
            self.db.save_paper_state(self.state, **kwargs)
        except Exception:
            self.storage_fault = True
            try:
                self.state = self.db.load_paper_state() or initial_state()
                self.storage_fault = False
            except Exception:
                pass  # Never persist uncertain in-memory transitions over the durable state.
            raise

    def queue(self, text, kind='notice'):
        self.state['outbox'].append(dict(id=uuid4().hex, kind=kind, text=text))

    def start(self):
        if self.state['active']:
            return 'Session already running.'
        if self.state['pending'] or self.state['outbox']:
            return 'Wait for the pending result and queued messages before starting.'
        self.state.update(active=True, session_id=uuid4().hex, completed=0, wins=0,
                          losses=0, avoids=0)
        self.save()
        return f'Session started: {self.cfg.session_trade_target} paper trades. Checks every {self.cadence // 60} minutes. Stop anytime.'

    def stop(self):
        self.state['active'] = False
        self.save()
        return 'Stopped new session signals. Any pending result will still be published. Background paper learning continues.'

    def acknowledge(self, event_id):
        self.state['outbox'] = [e for e in self.state['outbox'] if e['id'] != event_id]
        self.save()

    def unavailable(self, reason, now=None):
        now = int(time.time()) if now is None else now
        slot = now // self.cadence
        if (self.state['pending'] or self.state['outbox'] or now % self.cadence > 30
                or slot <= self.state['last_slot']):
            return
        self.state['last_slot'] = slot
        if self.state['active']:
            self.state['avoids'] += 1
            self.queue('AVOID · ' + reason)
        self.save()

    def tick(self, candles, now=None):
        if self.storage_fault:
            raise RuntimeError('Storage recovery uncertain; no paper trades allowed until restart')
        now = int(time.time()) if now is None else now
        rows = sorted({c['ts']: c for c in candles if c['ts'] + self.step <= now}.values(),
                      key=lambda c: c['ts'])
        if not rows:
            self.unavailable('No completed candles available.', now)
            return
        self.state['last_data_ts'] = rows[-1]['ts']
        pending = self.state['pending']
        if pending:
            target = next((c for c in rows if c['ts'] == pending['ts']), None)
            if target:
                trade = paper_result(pending, target, pending['payout'])
                if pending['publish']:
                    self.state['completed'] += 1
                    self.state['wins' if trade['result'] == 'win' else 'losses'] += 1
                    self.queue(f"{trade['result'].upper()} · EUR/USD · {self.cfg.paper_timeframe}\n"
                               f"Paper trade #{pending['id']} · Session {self.state['completed']}/{self.cfg.session_trade_target}\n"
                               f"Simulated P&L: {trade['pnl']:+.2f} units", 'result')
                    if self.state['completed'] >= self.cfg.session_trade_target:
                        self.state['active'] = False
                        self.queue(f"Session complete. Wins: {self.state['wins']}; losses: {self.state['losses']}; "
                                   f"AVOIDs: {self.state['avoids']}. Paper only.")
                self.state['pending'] = None
                self.save(trade=trade)
            elif rows[-1]['ts'] > pending['ts']:
                # Do not invent an outcome from a different candle after an outage.
                trade = dict(signal_id=pending['id'], ts=pending['ts'], pair=self.cfg.pair,
                             direction=str(pending['direction']), stake=0, payout=0,
                             result='void', pnl=0, entry=None, exit=None)
                if pending['publish']:
                    self.queue(f"VOID · Paper trade #{pending['id']}: expiry candle missing. Not counted as a win or loss.", 'result')
                self.state['pending'] = None
                self.save(trade=trade)
            return  # even a settled trade cannot generate a new signal in the same tick
        if self.state['outbox']:
            return  # failed Telegram delivery blocks subsequent predictions
        entry_ts = rows[-1]['ts'] + self.step
        # No stale/backfilled signals; only evaluate the current five-minute boundary.
        if now - entry_ts > 30:
            self.unavailable('Data stale or market closed. No paper trade opened.', now)
            return
        if entry_ts % self.cadence != 0:
            return
        slot = entry_ts // self.cadence
        if slot <= self.state['last_slot']:
            return
        self.state['last_slot'] = slot
        if len(rows) < 30 or any(b['ts'] - a['ts'] != self.step for a, b in zip(rows[-30:], rows[-29:])):
            if self.state['active']:
                self.state['avoids'] += 1
                self.queue('AVOID · Insufficient continuous, fresh candles.')
            self.save()
            return
        signal = self.predictor.predict(rows, self.cfg.paper_timeframe, now=now)
        if signal is None:
            if self.state['active']:
                self.state['avoids'] += 1
                self.queue('AVOID · Setup or safety checks did not pass. No paper trade opened.')
            self.save()
            return
        if (signal.ts != entry_ts or signal.timeframe != self.cfg.paper_timeframe
                or signal.pair != self.cfg.pair):
            raise ValueError('Prediction window/pair mismatch; paper trade not opened')
        pending = asdict(signal)
        pending.update(publish=self.state['active'], payout=self.cfg.payout_percent,
                       model_version=self.predictor.model.trained_at)
        self.state['pending'] = pending
        if pending['publish']:
            mode = 'DEMO — synthetic' if self.cfg.use_demo_data else 'LIVE DATA'
            self.queue(f"{'LONG' if signal.direction > 0 else 'SHORT'} · EUR/USD · {signal.timeframe}\n"
                       f"Paper trade #{{signal_id}} · {mode}\n"
                       f"Entry reference: {signal.entry:.5f}\nScore: {signal.confidence:.0%} (not a win probability)\n"
                       f"Window: {time.strftime('%H:%M:%S', time.gmtime(signal.ts))}–"
                       f"{time.strftime('%H:%M:%S', time.gmtime(signal.ts + self.step))} UTC\n"
                       'Paper only. No real order placed.', 'signal')
            self.state['outbox'][-1]['expires'] = signal.ts + self.step
        self.save(signal=pending)  # order, pending state and alert commit atomically
