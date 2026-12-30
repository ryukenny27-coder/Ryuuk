"""Weighted majority voting between indicators.

Rules (locked with the user):
  - Each indicator casts a weighted vote: LONG / SHORT / ABSTAIN.
  - The weighted majority wins.
  - Votes below the noise floor abstain (don't count either way).
  - A split (no clear majority, or too few active votes) BLOCKS the signal.
"""
from __future__ import annotations

from dataclasses import dataclass

from .indicators import Vote


@dataclass
class VoteResult:
    direction: int            # +1 / -1 / 0
    long_score: float
    short_score: float
    margin: float
    active_votes: int
    votes: list[Vote]

    @property
    def confirmed(self) -> bool:
        return self.direction != 0


def run_vote(votes: list[Vote], min_indicators: int = 3,
             margin: float = 0.15, abstain_noise: float = 0.30,
             weights: dict[str, float] | None = None) -> VoteResult:
    weights = weights or {}
    long_s = short_s = 0.0
    active = 0
    detailed: list[Vote] = []

    for v in votes:
        w = weights.get(v.name, v.weight)
        strength = v.strength
        if v.direction not in (-1, 1) or strength < abstain_noise:
            detailed.append(Vote(v.name, 0, strength, w))
            continue
        if v.direction == 1:
            long_s += strength * w
        elif v.direction == -1:
            short_s += strength * w
        active += 1
        detailed.append(v)

    if active < min_indicators:
        return VoteResult(0, long_s, short_s, 0.0, active, detailed)

    total = long_s + short_s or 1e-9
    norm_margin = abs(long_s - short_s) / total
    if long_s > short_s and norm_margin >= margin:
        direction = 1
    elif short_s > long_s and norm_margin >= margin:
        direction = -1
    else:
        direction = 0

    return VoteResult(direction, long_s, short_s, norm_margin, active, detailed)
