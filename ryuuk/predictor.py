"""Prediction pipeline: features -> regime -> indicator votes -> model -> signal.

All gating rules live here:
  - session hours, news block
  - daily signal cap
  - loss budget (max 1 loss in 20)
  - regime-adjusted confidence threshold
  - vote majority required
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from .config import get_config
from .indicators import all_indicators
from .model import SignalModel
from .regime import detect_regime, regime_adjustments
from .voting import run_vote


@dataclass
class Signal:
    ts: int
    pair: str
    timeframe: str
    direction: int           # +1 long / -1 short
    confidence: float
    entry: float
    target: float
    stop: float
    regime: str
    votes: dict = field(default_factory=dict)
    model_prob: float = 0.0

    def text(self) -> str:
        d = "LONG" if self.direction > 0 else "SHORT"
        return (
            f"{self.pair} {self.timeframe} -> {d}\n"
            f"Score: {self.confidence:.0%}\n"
            f"Entry: {self.entry:.5f} | Target: {self.target:.5f} | Stop: {self.stop:.5f}\n"
            f"Regime: {self.regime}"
        )


class Predictor:
    def __init__(self, model: SignalModel, db, respect_session: bool = True,
                 news_filter=None, cfg=None):
        self.cfg = cfg or get_config()
        self.model = model
        self.db = db
        self.indicators = all_indicators()
        self.respect_session = respect_session
        self.respect_budget = True
        self.respect_cap = True
        self.news = news_filter

    # ---- gating ----
    def _in_session(self, ts: int | None = None) -> bool:
        if not self.respect_session:
            return True
        t = time.gmtime(ts or int(time.time()))
        if t.tm_wday >= 5:
            return False
        for (start, end) in self.cfg.trade_hours_gmt:
            if start <= t.tm_hour < end:
                return True
        return False

    def _loss_budget_ok(self) -> bool:
        if not self.respect_budget:
            return True
        return not self.db.loss_budget_status(self.cfg.pair)["breached"]

    def _cap_ok(self) -> bool:
        if not self.respect_cap:
            return True
        return self.db.signals_today(self.cfg.pair) < self.cfg.signals_per_day_max

    def _news_ok(self) -> bool:
        if self.news is None:
            return True
        return not self.news.blocked()

    # ---- core ----
    def predict(self, candles: list[dict], timeframe: str, now: int | None = None) -> Signal | None:
        # need enough history for features, votes, and regime detection
        if len(candles) < 30:
            return None
        if (not self._in_session(now) or not self._loss_budget_ok()
                or not self._cap_ok() or not self._news_ok()):
            return None

        regime = detect_regime(candles)
        adj = regime_adjustments(regime, self.cfg.confidence_threshold)

        # regime dead-market => stand down
        if regime.name == "dead":
            return None

        # indicator votes (with evidence-based weights)
        votes = [ind.vote(self._ctx(candles)) for ind in self.indicators]
        result = run_vote(
            votes,
            min_indicators=self.cfg.vote_min_indicators,
            margin=self.cfg.vote_margin,
            abstain_noise=self.cfg.vote_abstain_noise,
            weights=self.model.vote_weights,
        )
        if not result.confirmed:
            return None  # split vote = no trade

        # model probability
        p_up = self.model.predict_proba(candles)
        if p_up is None:
            return None
        direction = result.direction
        # blend vote direction with model probability; require agreement in spirit
        model_dir = 1 if p_up >= 0.5 else -1
        if direction != model_dir:
            return None  # model disagrees strongly => block

        # confidence: model prob aligned with vote margin
        aligned_p = p_up if direction > 0 else 1 - p_up
        confidence = 0.55 * aligned_p + 0.45 * (0.5 + result.margin / 2)

        if confidence < adj["confidence_threshold"]:
            return None

        c = candles[-1]
        entry = c["close"]
        rng = (c["high"] - c["low"]) or entry * 0.0001
        if direction > 0:
            target, stop = entry + rng * 1.2, entry - rng * 0.8
        else:
            target, stop = entry - rng * 1.2, entry + rng * 0.8

        return Signal(
            ts=c["ts"] + (60 if timeframe == "1m" else 180), pair=self.cfg.pair, timeframe=timeframe,
            direction=direction, confidence=confidence,
            entry=entry, target=target, stop=stop, regime=regime.name,
            votes={v.name: v.direction for v in result.votes},
            model_prob=p_up,
        )

    @staticmethod
    def _ctx(candles: list[dict]) -> dict:
        from .features import build_context
        return build_context(candles)
