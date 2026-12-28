"""Automated lifecycle: continuous retraining, evidence-based vote weights,
backtest + forward-test validation, promotion, and maintenance (pruning).

No manual steps. Runs on a schedule from the live loop.
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

from .config import get_config
from .indicators import all_indicators
from .features import build_context
from .model import SignalModel

log = logging.getLogger("ryuuk.trainer")


def _as_dict(c) -> dict:
    if isinstance(c, dict):
        return c
    return {"ts": c.ts, "open": c.open, "high": c.high, "low": c.low,
            "close": c.close, "volume": c.volume}


class Trainer:
    def __init__(self, db, source):
        self.cfg = get_config()
        self.db = db
        self.source = source
        self.model_dir = Path("models")

    # ---------- evidence-based vote weights ----------
    def compute_vote_weights(self, candles: list[dict]) -> dict[str, float]:
        """Weight each indicator by how often its vote matched the outcome."""
        indicators = all_indicators()
        stats: dict[str, list[bool]] = {ind.name: [] for ind in indicators}
        for i in range(35, len(candles) - 1):
            window = candles[: i + 1]
            ctx = build_context(window)
            nxt = candles[i + 1]
            actual = 1 if nxt["close"] > nxt["open"] else -1
            for ind in indicators:
                v = ind.vote(ctx)
                if v.strength < 0.3 or v.direction == 0:
                    continue
                stats[ind.name].append(v.direction == actual)

        weights: dict[str, float] = {}
        for name, outcomes in stats.items():
            if len(outcomes) < 20:
                weights[name] = 1.0
                continue
            acc = sum(outcomes) / len(outcomes)
            weights[name] = max(0.2, min(2.0, acc * 2.0))  # 0.4..2.0 range
        return weights

    # ---------- full training run ----------
    def run(self) -> dict | None:
        cfg = self.cfg
        try:
            candles_1m = [_as_dict(c) for c in self.source.fetch_history("1m", limit=1500)]
            if len(candles_1m) < cfg.train_min_samples:
                log.info("not enough data to retrain (%d)", len(candles_1m))
                return None

            # split: oldest -> train, newest -> holdout validation
            holdout_n = int(len(candles_1m) * cfg.holdout_ratio)
            train_c = candles_1m[:-holdout_n]
            hold_c = candles_1m[-holdout_n:]

            vote_weights = self.compute_vote_weights(train_c)
            candidate = SignalModel(cfg.model_type)
            metrics = candidate.train(train_c, vote_stats=vote_weights)

            # validate on holdout via prediction accuracy
            from .features import extract_features, make_label
            correct = total = 0
            for i in range(30, len(hold_c)):
                f = extract_features(hold_c[: i + 1])
                if not f or make_label(hold_c[: i + 1]) == 0:
                    continue
                proba = candidate.predict_proba(hold_c[: i + 1])
                if proba is None:
                    continue
                pred = 1 if proba >= 0.5 else -1
                actual = make_label(hold_c[: i + 1])
                correct += pred == actual
                total += 1
            holdout_acc = correct / total if total else 0.0
            metrics["holdout_accuracy"] = round(holdout_acc, 4)
            metrics["holdout_samples"] = total

            active = self.db.active_model()
            if active:
                prev = json.loads(active["metrics_json"])
                if holdout_acc < prev.get("holdout_accuracy", 1.0):
                    log.info("holdout worse than active (%.3f < %.3f) — skipping promotion",
                             holdout_acc, prev.get("holdout_accuracy", 1.0))
                    return None

            path = candidate.save(str(self.model_dir / f"model_{int(time.time())}.pkl"))
            self.db.register_model(metrics, path, note="auto-retrain")
            log.info("model promoted: holdout=%.3f train=%.3f", holdout_acc, metrics["accuracy"])
            return {"path": path, "metrics": metrics}
        except Exception as e:
            log.warning("retrain failed: %s", e)
            return None

    # ---------- maintenance ----------
    def maintenance(self) -> dict:
        pruned = self.db.prune_candles(self.cfg.candle_retention_days)
        # keep only the newest N models on disk, remove old artifacts
        models = sorted(self.model_dir.glob("model_*.pkl"))
        keep = 5
        removed = 0
        for old in models[:-keep]:
            old.unlink(missing_ok=True)
            removed += 1
        log.info("maintenance: pruned %d candles, removed %d old models", pruned, removed)
        return {"candles_pruned": pruned, "models_removed": removed}
