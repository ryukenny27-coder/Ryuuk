"""Non-lagging feature engine.

Every feature is computed from completed candles only. Features feed the model and
the indicator context.
"""
from __future__ import annotations



def build_context(candles: list[dict]) -> dict:
    """Context for indicator voting: uses completed candles only."""
    c = candles[-1]
    completed = candles[:-1]
    closes = [x["close"] for x in completed]
    ranges = [x["high"] - x["low"] for x in completed]

    n = min(20, len(completed))
    return {
        "o": c["open"], "h": c["high"], "l": c["low"], "c": c["close"],
        "closes": closes[-40:] or closes,
        "ranges": ranges[-20:],
        "recent_high": max(x["high"] for x in completed[-n:]) if completed else c["high"],
        "recent_low": min(x["low"] for x in completed[-n:]) if completed else c["low"],
        "prev_high": max(x["high"] for x in completed[-n:-1]) if len(completed) > 1 else c["high"],
        "prev_low": min(x["low"] for x in completed[-n:-1]) if len(completed) > 1 else c["low"],
    }


def extract_features(candles: list[dict]) -> list[float]:
    """Feature vector for the model. Uses only info available at candle time."""
    if len(candles) < 30:
        return []
    ctx = build_context(candles)
    closes = [x["close"] for x in candles[:-1]]
    ranges = [x["high"] - x["low"] for x in candles[:-1]]
    o, h, l, c = ctx["o"], ctx["h"], ctx["l"], ctx["c"]
    rng = (h - l) or 1e-9

    # candle shape
    body = (c - o) / rng
    upper_wick = (h - max(o, c)) / rng
    lower_wick = (min(o, c) - l) / rng

    # momentum over last k completed candles
    def mom(k: int) -> float:
        if len(closes) < k:
            return 0.0
        return (closes[-1] - closes[-k]) / (abs(closes[-k]) or 1e-9)

    m3 = mom(3)
    m6 = mom(6)

    # range expansion vs average
    avg_range = sum(ranges[-20:]) / len(ranges[-20:]) or 1e-9
    vol_ratio = rng / avg_range

    # position in recent range
    n = min(20, len(candles) - 1)
    hi = max(x["high"] for x in candles[-n:])
    lo = min(x["low"] for x in candles[-n:])
    pos = (c - lo) / (hi - lo or 1e-9)

    # consecutive directional closes
    ups = sum(1 for i in range(1, min(5, len(closes))) if closes[-i] > closes[-i - 1])

    # --- target: next candle direction (label) ---
    return [
        body, upper_wick, lower_wick,
        m3, m6,
        vol_ratio,
        pos,
        (ups / 5.0) - 0.5,
        (c - closes[-1]) / (abs(closes[-1]) or 1e-9),
    ]


def make_label(candles: list[dict]) -> int:
    """Direction of the final candle. Pass the target candle, never feature inputs."""
    if len(candles) < 2:
        return 0
    o, c = candles[-1]["open"], candles[-1]["close"]
    if c > o:
        return 1
    if c < o:
        return -1
    return 0


FEATURE_NAMES = [
    "body", "upper_wick", "lower_wick",
    "mom_3", "mom_6", "vol_ratio", "range_pos",
    "up_streak", "last_delta",
]


def supervised_samples(candles: list[dict], step: int = 60):
    """Features end at T; labels use T+1. Never label T using T's own features."""
    for i in range(29, len(candles) - 1):
        recent = candles[i - 29:i + 2]
        if any(b["ts"] - a["ts"] != step for a, b in zip(recent, recent[1:])):
            continue  # no targets across market closures or missing candles
        features = extract_features(candles[:i + 1])
        label = make_label(candles[i:i + 2])
        if features and label:
            yield candles[:i + 1], features, label
