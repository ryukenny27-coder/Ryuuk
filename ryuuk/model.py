"""Prediction model: pure-Python logistic regression on non-lagging features.

No numpy / no scikit-learn — deliberately, so the bot installs on any device
(including Termux on a phone) without compiling C extensions. A standardized
logistic regression trained with full-batch gradient descent is fast and
accurate for this small feature set.

Also produces per-indicator vote weights from historical performance, so the
voting system's weights are evidence-based, not guessed.
"""
from __future__ import annotations

import math
import json
import time
from pathlib import Path

from .features import extract_features, supervised_samples


class SignalModel:
    def __init__(self, model_type: str = "logreg"):
        self.model_type = model_type
        self.weights: list[float] = []
        self.bias: float = 0.0
        self.mean: list[float] = []
        self.std: list[float] = []
        self.vote_weights: dict[str, float] = {}
        self.trained_at: str = ""
        self.model = None  # kept for interface compatibility (load/active_model)

    # ---------- math helpers ----------
    @staticmethod
    def _sigmoid(z: float) -> float:
        if z >= 0:
            return 1.0 / (1.0 + math.exp(-z))
        e = math.exp(z)
        return e / (1.0 + e)

    def _standardize(self, x: list[float]) -> list[float]:
        return [(v - m) / (s or 1.0) for v, m, s in zip(x, self.mean, self.std)]

    @staticmethod
    def _dot(w: list[float], x: list[float]) -> float:
        return sum(wi * xi for wi, xi in zip(w, x))

    # ---------- training ----------
    def train(self, candles: list[dict], vote_stats: dict[str, float] | None = None) -> dict:
        rows, labels = [], []
        for _, features, label in supervised_samples(candles, getattr(self, "step", 60)):
            rows.append(features)
            labels.append(label)

        if len(rows) < 50:
            raise ValueError(f"Not enough samples to train: {len(rows)}")

        n_features = len(rows[0])

        # feature standardization (mean/std) for stable gradient descent
        self.mean = [sum(r[j] for r in rows) / len(rows) for j in range(n_features)]
        self.std = [
            (sum((r[j] - self.mean[j]) ** 2 for r in rows) / len(rows)) ** 0.5
            for j in range(n_features)
        ]

        X = [self._standardize(r) for r in rows]
        y01 = [1 if y > 0 else 0 for y in labels]  # 1 = up, 0 = down

        self.weights = [0.0] * n_features
        self.bias = 0.0

        # full-batch gradient descent
        lr = 0.1
        epochs = 400
        n = len(X)
        for _ in range(epochs):
            gw = [0.0] * n_features
            gb = 0.0
            for x, y in zip(X, y01):
                p = self._sigmoid(self._dot(self.weights, x) + self.bias)
                err = p - y
                for j in range(n_features):
                    gw[j] += err * x[j]
                gb += err
            for j in range(n_features):
                self.weights[j] -= lr * gw[j] / n
            self.bias -= lr * gb / n

        self.model = {"weights": self.weights, "bias": self.bias,
                      "mean": self.mean, "std": self.std}
        self.trained_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

        if vote_stats:
            self.vote_weights = {k: max(0.2, min(2.0, v)) for k, v in vote_stats.items()}
        return self.metrics(X, y01)

    def metrics(self, X: list[list[float]], y01: list[int]) -> dict:
        if not X or not y01:
            return {"accuracy": 0.0, "samples": 0, "importance": None}
        correct = 0
        for x, y in zip(X, y01):
            p = self._sigmoid(self._dot(self.weights, x) + self.bias)
            if (1 if p >= 0.5 else 0) == y:
                correct += 1
        acc = correct / len(y01)
        # feature importance = absolute standardized weight
        importance = [round(abs(w), 6) for w in self.weights]
        return {"accuracy": round(acc, 4), "samples": len(y01), "importance": importance}

    def predict_proba(self, candles: list[dict]) -> float | None:
        """P(next candle closes UP), using only info up to `candles`."""
        if not self.weights:
            return None
        f = extract_features(candles)
        if not f:
            return None
        x = self._standardize(f)
        return self._sigmoid(self._dot(self.weights, x) + self.bias)

    # ---------- persistence ----------
    def save(self, path: str) -> str:
        from .storage import write_json
        write_json(path, {"version": 2, "model": self.model, "weights": self.vote_weights,
                          "type": self.model_type, "trained_at": self.trained_at,
                          "data_mode": getattr(self, "data_mode", "demo"),
                          "step": getattr(self, "step", 60)})
        return path

    def load(self, path: str) -> bool:
        # Legacy pickle files are deliberately not deserialized.
        if Path(path).suffix != ".json":
            return False
        try:
            data = json.loads(Path(path).read_text())
            if data.get("version") != 2:
                return False
            m = data["model"]
            weights, mean, std = m["weights"], m["mean"], m["std"]
            if not (len(weights) == len(mean) == len(std) == 9):
                return False
            if not all(math.isfinite(float(v)) for v in weights + mean + std + [m["bias"]]):
                return False
            self.weights, self.mean, self.std = [float(v) for v in weights], [float(v) for v in mean], [float(v) for v in std]
            self.bias = float(m["bias"])
            self.vote_weights = data.get("weights", {})
            self.model_type = "logreg"
            self.trained_at = data.get("trained_at", "")
            self.data_mode = data["data_mode"]
            self.step = data["step"]
            self.model = m
            return True
        except (OSError, ValueError, KeyError, TypeError):
            return False
