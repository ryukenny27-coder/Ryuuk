"""Instant alert delivery: Telegram + dashboard push. Zero queues, fire-and-forget."""
from __future__ import annotations

import logging

import requests

log = logging.getLogger("ryuuk.alerts")


class Alerter:
    def __init__(self, cfg):
        self.cfg = cfg
        self.dashboard_base = f"http://127.0.0.1:{cfg.dashboard_port}"

    def send(self, signal) -> None:
        self._telegram(signal.text())
        self._dashboard(signal)

    def _telegram(self, text: str) -> None:
        if not (self.cfg.telegram_bot_token and self.cfg.telegram_chat_id):
            return
        try:
            requests.post(
                f"https://api.telegram.org/bot{self.cfg.telegram_bot_token}/sendMessage",
                json={"chat_id": self.cfg.telegram_chat_id, "text": text},
                timeout=5,
            )
        except Exception as e:
            log.warning("telegram alert failed (%s)", type(e).__name__)

    def _dashboard(self, signal) -> None:
        try:
            requests.post(
                f"{self.dashboard_base}/api/signal",
                json={
                    "ts": signal.ts, "pair": signal.pair, "timeframe": signal.timeframe,
                    "direction": signal.direction, "confidence": signal.confidence,
                    "entry": signal.entry, "target": signal.target, "stop": signal.stop,
                    "regime": signal.regime, "votes": signal.votes,
                },
                timeout=3,
            )
        except Exception as e:
            log.debug("dashboard push failed (%s)", type(e).__name__)
