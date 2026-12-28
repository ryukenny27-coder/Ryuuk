"""Ryuuk entry point.

Usage:
  python -m ryuuk.main train      # train + validate + register a model
  python -m ryuuk.main backtest   # backtest on history, print metrics
  python -m ryuuk.main live       # run the live stream + dashboard + auto-loop
  python -m ryuuk.main demo       # quick end-to-end run on synthetic data
"""
from __future__ import annotations

import asyncio
import logging
import sys

from .alerts import Alerter
from .backtest import backtest as run_backtest
from .config import get_config
from .data import get_source
from .db import get_database
from .forward_test import ForwardTester
from .model import SignalModel
from .news import NewsFilter
from .predictor import Predictor
from .trainer import Trainer

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
log = logging.getLogger("ryuuk")


def build_predictor(db, source, cfg, news_filter=None) -> Predictor:
    model = SignalModel(cfg.model_type)
    active = db.active_model()
    if active and model.load(active["model_path"]):
        log.info("loaded active model (%s)", active["model_path"])
    else:
        log.info("no active model yet — training a fresh one")
        result = Trainer(db, source).run()
        if result is None:
            log.warning("training produced no model; running in untrained mode")
        elif model.load(result["path"]):
            log.info("loaded freshly trained model (%s)", result["path"])
        else:
            log.warning("fresh model could not be loaded; running in untrained mode")
    return Predictor(model, db, news_filter=news_filter)


def cmd_train(db, source, cfg):
    t = Trainer(db, source)
    result = t.run()
    if result:
        log.info("trained: %s", result["metrics"])
        log.info("maintenance: %s", t.maintenance())
    else:
        log.info("training skipped (not enough data or worse than active)")


def cmd_backtest(db, source, cfg):
    predictor = build_predictor(db, source, cfg)
    for tf in cfg.timeframes:
        candles = [
            {"ts": c.ts, "open": c.open, "high": c.high, "low": c.low,
             "close": c.close, "volume": c.volume}
            for c in source.fetch_history(tf, limit=1500)
        ]
        res = run_backtest(predictor, candles, tf)
        log.info("backtest %s: %s", tf, res)


def _signal_dict(sig) -> dict:
    return {
        "ts": sig.ts, "pair": sig.pair, "timeframe": sig.timeframe,
        "direction": sig.direction, "confidence": sig.confidence,
        "entry": sig.entry, "target": sig.target, "stop": sig.stop,
        "regime": sig.regime, "votes": sig.votes, "model_prob": sig.model_prob,
    }


async def _live_loop(predictor, db, source, cfg, alerter, fwd, news):
    candle_store: dict[str, list[dict]] = {tf: [] for tf in cfg.timeframes}
    pending: dict[int, dict] = {}  # signal_id -> {"ts": entry candle ts, "tf": timeframe}

    # recover unsettled signals from before a restart
    for old in db.unsettled_signals(cfg.pair):
        pending[old["id"]] = {"ts": old["ts"], "tf": old["timeframe"]}

    async def on_candle(c, tf):
        row = {"ts": c.ts, "open": c.open, "high": c.high, "low": c.low,
               "close": c.close, "volume": c.volume}
        db.upsert_candles([dict(row, pair=cfg.pair, timeframe=tf)])
        candle_store[tf].append(row)
        if len(candle_store[tf]) > 500:
            candle_store[tf] = candle_store[tf][-500:]

        # settle pending signals for THIS timeframe whose entry candle has closed
        for sid, info in list(pending.items()):
            if info["tf"] != tf or info["ts"] >= c.ts:
                continue
            entry_ts = pending.pop(sid)["ts"]  # pop once, before building the window
            after = [x for x in candle_store[tf] if x["ts"] > entry_ts]
            if fwd and after:
                fwd.settle_signal(sid, after[-2:])

        sig = predictor.predict(candle_store[tf], tf)
        if sig is not None:
            sid = db.save_signal(_signal_dict(sig))
            pending[sid] = {"ts": sig.ts, "tf": tf}
            alerter.send(sig)
            log.info("SIGNAL %s", sig.text().replace("\n", " | "))

    log.info("streaming live for %s ...", cfg.pair)
    await source.stream(cfg.timeframes, on_candle)


def cmd_live(db, source, cfg):
    news = NewsFilter(source, cfg.block_news_minutes)
    news.refresh()
    predictor = build_predictor(db, source, cfg, news_filter=news)
    alerter = Alerter(cfg)
    fwd = ForwardTester(db, alerter)

    async def _main():
        import uvicorn
        from .dashboard import create_app

        dash = asyncio.create_task(
            uvicorn.Server(uvicorn.Config(create_app(db), host="0.0.0.0",
                                          port=cfg.dashboard_port,
                                          log_level="warning")).serve()
        )

        async def _schedule_retrain():
            t = Trainer(db, source)
            while True:
                await asyncio.sleep(cfg.retrain_every_minutes * 60)
                t.run()
                t.maintenance()
                news.refresh()

        async def _schedule_news():
            while True:
                await asyncio.sleep(15 * 60)  # refresh calendar every 15 min
                news.refresh()

        retrainer = asyncio.create_task(_schedule_retrain())
        news_task = asyncio.create_task(_schedule_news())
        try:
            await _live_loop(predictor, db, source, cfg, alerter, fwd, news)
        finally:
            retrainer.cancel()
            news_task.cancel()
            dash.cancel()

    try:
        asyncio.run(_main())
    except KeyboardInterrupt:
        log.info("stopped")


def cmd_demo(db, source, cfg):
    """End-to-end dry run on synthetic data: train, backtest, simulate a few signals."""
    predictor = build_predictor(db, source, cfg)
    candles = [
        {"ts": c.ts, "open": c.open, "high": c.high, "low": c.low,
         "close": c.close, "volume": c.volume}
        for c in source.fetch_history("1m", limit=1500)
    ]
    res = run_backtest(predictor, candles, "1m")
    log.info("demo backtest: %s", res)
    Trainer(db, source).maintenance()


COMMANDS = {
    "train": cmd_train,
    "backtest": cmd_backtest,
    "live": cmd_live,
    "demo": cmd_demo,
}


def main():
    cfg = get_config()
    db = get_database(cfg)
    backend = "Supabase" if cfg.supabase_db_url else "SQLite (local)"
    log.info("database backend: %s", backend)
    source = get_source(cfg)
    if cfg.use_demo_data:
        log.warning("TWELVEDATA_API_KEY not set — running in DEMO mode with synthetic data")
    cmd = sys.argv[1] if len(sys.argv) > 1 else "demo"
    if cmd not in COMMANDS:
        print(f"unknown command: {cmd}\navailable: {', '.join(COMMANDS)}")
        sys.exit(1)
    COMMANDS[cmd](db, source, cfg)


if __name__ == "__main__":
    main()
