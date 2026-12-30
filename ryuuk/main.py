"""CLI for paper-only Ryuuk. Run `python -m ryuuk.main live` for Telegram controls."""
from __future__ import annotations

import asyncio
import logging
import sys
import tempfile
from pathlib import Path

from .backtest import backtest
from .config import get_config
from .data import DemoDataSource, completed_candles, get_source
from .db import SQLiteDatabase, get_database
from .predictor import Predictor
from .runtime import PaperService, single_instance
from .trainer import Trainer

log = logging.getLogger('ryuuk')


def cmd_train(db, source, cfg):
    trainer = Trainer(db, source, cfg)
    result = trainer.run()
    log.info('%s', trainer.last_status)
    return result


def cmd_backtest(db, source, cfg):
    trainer = Trainer(db, source, cfg)
    model = trainer.load_active()
    if not model:
        log.warning('No compatible trained model. Run train; an unqualified candidate will not be forced into service.')
        return None
    predictor = Predictor(model, db, cfg=cfg)
    step = 60 if cfg.paper_timeframe == '1m' else 180
    candles = [vars(c).copy() for c in completed_candles(source.fetch_history(cfg.paper_timeframe, 1500), step)]
    result = backtest(predictor, candles, cfg.paper_timeframe)
    log.info('Historical replay (not independent validation): %s', result)
    return result


def cmd_live(db, source, cfg):
    try:
        asyncio.run(PaperService(db, source, cfg).run())
    except KeyboardInterrupt:
        log.info('Stopped. Pending paper trades and queued messages are saved for restart.')


def cmd_demo(db, source, cfg):
    cmd_train(db, source, cfg)
    cmd_backtest(db, source, cfg)
    log.info('Synthetic demo complete. No real orders or external database writes.')


def cmd_doctor(db, source, cfg):
    from .diagnostics import connection_report
    print(connection_report(source, cfg))


COMMANDS = {'doctor': cmd_doctor, 'train': cmd_train, 'backtest': cmd_backtest, 'live': cmd_live, 'demo': cmd_demo}


def main():
    command = sys.argv[1] if len(sys.argv) > 1 else 'demo'
    if command not in COMMANDS:
        print(f"unknown command: {command}\navailable: {', '.join(COMMANDS)}")
        sys.exit(1)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(name)s %(levelname)s %(message)s')
    cfg = get_config()
    if command == 'demo':
        # Force synthetic data + temporary local storage, regardless of real credentials.
        from copy import copy
        cfg = copy(cfg)
        cfg.use_demo_data = True
        cfg.supabase_db_url = ''
        with tempfile.TemporaryDirectory(prefix='ryuuk-demo-') as directory:
            cfg.state_dir = str(Path(directory) / 'state')
            db = SQLiteDatabase(str(Path(directory) / 'demo.db'))
            return cmd_demo(db, DemoDataSource(), cfg)
    if command == 'doctor':
        return cmd_doctor(None, get_source(cfg), cfg)
    db = get_database(cfg)
    log.info('EUR/USD · %s · PAPER ONLY', 'DEMO SYNTHETIC' if cfg.use_demo_data else 'LIVE DATA')
    with single_instance(db, cfg):
        return COMMANDS[command](db, get_source(cfg), cfg)


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        log.error('Startup/command failed (%s). Check configuration, storage and provider access; details suppressed to protect credentials.', type(exc).__name__)
        sys.exit(1)
