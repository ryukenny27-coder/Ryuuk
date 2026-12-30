"""Continuous paper-only service with independent learning and Telegram tasks."""
import asyncio
from contextlib import contextmanager
import logging
from pathlib import Path
import time

from .data import candle_timing, completed_candles
from .model import SignalModel
from .news import NewsFilter
from .paper import PaperEngine
from .predictor import Predictor
from .telegram import ControlRoom, TelegramClient
from .trainer import Trainer
from .storage import write_json

log = logging.getLogger('ryuuk.runtime')


@contextmanager
def single_instance(db, cfg):
    """Prevent two workers settling the same orders or polling the same bot."""
    if hasattr(db, 'path'):
        import fcntl
        path = Path(str(Path(db.path).resolve()) + '.lock')
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('a') as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError('Another Ryuuk process is already using this database') from None
            try:
                yield
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)
    else:
        with db._lock:
            locked = db._conn.execute('SELECT pg_try_advisory_lock(729851143)').fetchone()[0]
        if not locked:
            raise RuntimeError('Another Ryuuk process is already using this database')
        try:
            yield
        finally:
            with db._lock:
                db._conn.execute('SELECT pg_advisory_unlock(729851143)')


class PaperService:
    def __init__(self, db, source, cfg, telegram=None):
        self.db, self.source, self.cfg = db, source, cfg
        self.trainer = Trainer(db, source, cfg)
        self.news = NewsFilter(source, cfg.block_news_minutes)
        self.news.max_age_seconds = cfg.news_max_age_seconds
        model = self.trainer.load_active() or SignalModel()
        self.predictor = Predictor(model, db, news_filter=self.news, cfg=cfg)
        # User's loss / AVOID counts are training targets, not fake performance caps.
        # This is paper-only; never reuse these overrides for real-money execution.
        self.predictor.respect_budget = False
        self.predictor.respect_cap = False
        self.engine = PaperEngine(db, self.predictor, cfg)
        self.telegram = telegram
        if telegram is None and cfg.telegram_bot_token and cfg.telegram_chat_id and cfg.telegram_owner_id:
            if not cfg.telegram_chat_id.isdigit() or not cfg.telegram_owner_id.isdigit():
                raise ValueError('Telegram chat and owner IDs must be positive numeric private-chat IDs')
            self.telegram = TelegramClient(cfg.telegram_bot_token, cfg.telegram_chat_id)
        self.repair_requested = False
        self.last_data_error = ''
        self.last_timing = candle_timing([], self.engine.step)
        self.control = ControlRoom(self.engine, self.trainer, cfg, self.request_repair)
        self.training_lock = asyncio.Lock()

    def request_repair(self):
        self.repair_requested = True

    def reload_model(self):
        model = self.trainer.load_active()
        if model:
            self.predictor.model = model
            return True
        return False

    async def fetch_candles(self):
        """A provider may publish just after :02. Retry, but never extend entry age."""
        boundary = int(time.time()) // self.engine.cadence * self.engine.cadence
        deadline = boundary + 30
        for attempt in range(3):
            candles = await asyncio.to_thread(self.source.fetch_history, self.cfg.paper_timeframe, 300)
            now = time.time()
            self.last_timing = candle_timing(candles, self.engine.step, now)
            if (self.last_timing['entry_fresh'] or self.cfg.use_demo_data or attempt == 2
                    or now + 10 > deadline):
                return completed_candles(candles, self.engine.step, now)
            await asyncio.sleep(10)
        return []

    async def refresh(self):
        step = self.engine.step
        candles = await self.fetch_candles()
        if not candles:
            raise ValueError('No valid completed candles')
        rows = [vars(c).copy() for c in candles]
        self.db.upsert_candles([dict(c, pair=self.cfg.pair, timeframe=self.cfg.paper_timeframe) for c in rows])
        # Shadow labels are evaluated only after a prediction was saved on a previous tick.
        if not self.training_lock.locked():
            async with self.training_lock:
                if int(time.time()) - rows[-1]['ts'] - step <= 30 and self.trainer.observe(rows):
                    self.reload_model()
        self.engine.tick(rows)
        self.last_data_error = ''
        return rows

    async def deliver(self):
        if not self.telegram:
            return
        for event in list(self.engine.state['outbox']):
            text = event['text']
            if event.get('expires', float('inf')) <= time.time():
                text = 'HISTORICAL — EXPIRED. Do not enter now.\n' + text
            await asyncio.to_thread(self.telegram.send, text)
            self.engine.acknowledge(event['id'])

    async def repair(self):
        self.repair_requested = False
        checks = []
        try:
            self.db.load_paper_state()
            checks.append('Storage OK')
        except Exception:
            checks.append('Storage needs owner attention')
        try:
            await asyncio.to_thread(self.news.refresh)
            if not self.news.available:
                checks.append(f'News unavailable — new signals blocked ({self.news.last_error})')
            elif self.news.blocked():
                checks.append('News/holiday block active — new signals blocked')
            else:
                checks.append('News OK — public weekly EUR/USD calendar')
        except Exception:
            checks.append('News needs owner attention')
        try:
            await self.refresh()
            age = self.last_timing['close_age']
            if self.last_timing['current']:
                checks.append(f'Data current — latest candle closed {age}s ago')
                if not self.last_timing['entry_fresh']:
                    checks.append('Entry window closed — wait for the next boundary')
            else:
                checks.append(f'Data delayed / market closed — latest candle closed {age}s ago; new signals blocked')
        except Exception:
            checks.append('Data unavailable — check provider/key/plan')
        checks.append('Valid model reloaded' if self.reload_model() else 'Model unavailable — waiting for training')
        if self.telegram:
            self.engine.queue('🔧 Health report\n' + '\n'.join(checks))
            self.engine.save()

    async def data_loop(self):
        while True:
            try:
                if self.repair_requested:
                    await self.repair()
                else:
                    await self.refresh()
            except Exception as exc:
                self.last_data_error = type(exc).__name__
                try:
                    self.engine.unavailable('Market data unavailable. No paper trade opened.')
                except Exception:
                    log.warning('Could not save data-unavailable status; storage needs attention')
                log.warning('Paper/data cycle failed (%s); retry next minute', type(exc).__name__)
            try:
                write_json(Path(self.cfg.state_dir) / 'heartbeat.json',
                           {'updated_at': time.time(), 'data_error': self.last_data_error,
                            'last_candle_ts': self.engine.state['last_data_ts']})
            except OSError:
                log.warning('Heartbeat storage unavailable')
            await asyncio.sleep(60 - time.time() % 60 + 2)

    async def learning_loop(self):
        """Wake each minute. Retrain only on schedule; no concurrent training jobs."""
        last_train, last_news = 0., 0.
        while True:
            try:
                now = time.time()
                if now - last_news >= 900:
                    await asyncio.to_thread(self.news.refresh)
                    last_news = now
                if now - last_train >= self.cfg.retrain_every_minutes * 60:
                    async with self.training_lock:
                        result = await asyncio.to_thread(self.trainer.run)
                        if result and result['promoted']:
                            self.reload_model()
                        await asyncio.to_thread(self.trainer.maintenance)
                    last_train = now
            except Exception as exc:
                log.warning('Learning cycle failed (%s); retry next minute', type(exc).__name__)
            await asyncio.sleep(60)

    async def telegram_loop(self):
        if not self.telegram:
            log.warning('Telegram disabled: configure token, private chat ID and owner ID')
            await asyncio.Event().wait()
        while True:
            try:
                await self.deliver()
                state = self.engine.state
                # On first boot, discard queued old commands to prevent surprise sessions.
                if not state.get('telegram_initialized'):
                    old = await asyncio.to_thread(self.telegram.updates, -1)
                    state['offset'] = max([u['update_id'] + 1 for u in old] or [0])
                    state['telegram_initialized'] = True
                    self.engine.save()
                    await asyncio.to_thread(self.telegram.register)
                updates = await asyncio.to_thread(self.telegram.updates, state['offset'])
                for update in updates:
                    if update['update_id'] < state['offset']:
                        continue
                    response = self.control.handle(update)
                    if response:
                        text, menu = response
                        if 'callback_query' in update:
                            await asyncio.to_thread(self.telegram.edit,
                                                    update['callback_query']['message']['message_id'], text, menu)
                        else:
                            await asyncio.to_thread(self.telegram.send, text, menu)
                        if 'callback_query' in update:
                            await asyncio.to_thread(self.telegram.call, 'answerCallbackQuery',
                                                    {'callback_query_id': update['callback_query']['id']})
                    state['offset'] = update['update_id'] + 1
                    self.engine.save()
            except Exception as exc:
                log.warning('Telegram cycle failed (%s); queued results retained', type(exc).__name__)
                await asyncio.sleep(5)

    async def run(self):
        tasks = [asyncio.create_task(loop()) for loop in
                 (self.data_loop, self.learning_loop, self.telegram_loop)]
        try:
            await asyncio.gather(*tasks)
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
