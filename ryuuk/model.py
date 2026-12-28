"""Prediction model: lightweight GBM / logistic classifier on non-lagging features.

Also produces per-indicator vote weights from historical performance, so the
voting system's weights are evidence-based, not guessed.
"""
from __future__ import annotations

import json
import math
import pickle
import time
from pathlib import Path

from .features import extract_features, make_label, FEATURE_NAMES


class SignalModel:
    def __init__(self, model_type: str = "gbm"):
        self.model_type = model_type
        self.model = None
        self.vote_weights: dict[str, float] = {}
        self.trained_at: str = ""

    # ---------- training ----------
    def train(self, candles: list[dict], vote_stats: dict[str, float] | None = None) -> dict:
        import numpy as np

        rows, labels = [], []
        for i in range(30, len(candles)):
            f = extract_features(candles[:i + 1])
            if not f:
                continue
            y = make_label(candles[:i + 1])
            if y == 0:
                continue
            rows.append(f)
            labels.append(y)

        if len(rows) < 200:
            raise ValueError(f"Not enough samples to train: {len(rows)}")

        X = np.array(rows)
        y = np.array(labels)

        if self.model_type == "logreg":
            from sklearn.linear_model import LogisticRegression
            self.model = LogisticRegression(max_iter=1000)
        else:
            from sklearn.ensemble import GradientBoostingClassifier
            self.model = GradientBoostingClassifier(
                n_estimators=120, max_depth=3, learning_rate=0.05,
                subsample=0.9, random_state=42,
            )
        self.model.fit(X, y)
        self.trained_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

        # evidence-based vote weights from historical indicator performance
        if vote_stats:
            self.vote_weights = {
                k: max(0.2, min(2.0, v)) for k, v in vote_stats.items()
            }
        return self.metrics(X, y)

    def metrics(self, X, y) -> dict:
        import numpy as np
        if self.model is None or len(y) == 0:
            return {"accuracy": 0.0, "samples": 0}
        pred = self.model.predict(X)
        acc = float((pred == y).mean())
        # per-feature importance mapped to vote names (heuristic: keep raw)
        try:
            imp = self.model.feature_importances_
        except AttributeError:
            imp = None
        imp_list = imp.tolist() if imp is not None else None
        return {"accuracy": round(acc, 4), "samples": len(y), "importance": imp_list}

    def predict_proba(self, candles: list[dict]) -> float | None:
        """P(next candle closes UP), using only info up to `candles`."""
        if self.model is None:
            return None
        f = extract_features(candles)
        if not f:
            return None
        import numpy as np
        proba = self.model.predict_proba(np.array([f]))[0]
        # classes are [-1, 1]; map to P(up)
        idx = list(self.model.classes_).index(1) if 1 in self.model.classes_ else None
        return float(proba[idx]) if idx is not None else None

    # ---------- persistence ----------
    def save(self, path: str) -> str:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as fh:
            pickle.dump({"model": self.model, "weights": self.vote_weights,
                         "type": self.model_type, "trained_at": self.trained_at}, fh)
        return path

    def load(self, path: str) -> bool:
        if not Path(path).exists():
            return False
        with open(path, "rb") as fh:
            data = pickle.load(fh)
        self.model = data["model"]
        self.vote_weights = data.get("weights", {})
        self.model_type = data.get("type", self.model_type)
        self.trained_at = data.get("trained_at", "")
        return self.model is not None
