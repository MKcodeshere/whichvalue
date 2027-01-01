"""Paired comparison of two arms: EX, bootstrap interval and McNemar's exact test."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.stats import binomtest


@dataclass(frozen=True)
class Comparison:
    n: int
    ex_a: float
    ex_b: float
    delta: float  # ex_b - ex_a
    ci_low: float
    ci_high: float
    wins: int  # b right and a wrong
    losses: int  # a right and b wrong
    p_value: float


def compare(
    a: Sequence[int], b: Sequence[int], *, resamples: int = 10_000, seed: int = 20270101
) -> Comparison:
    """Compare 0/1 scores of the same questions. EX and differences are points of 100."""
    n = len(a)
    if n == 0 or len(b) != n:
        raise ValueError(f"need two non-empty lists of one length, got {n} and {len(b)}")
    wins = sum(y > x for x, y in zip(a, b, strict=True))
    losses = sum(x > y for x, y in zip(a, b, strict=True))

    # Resampling n pairs with replacement draws (wins, losses, ties) from a multinomial.
    counts = np.random.default_rng(seed).multinomial(
        n, [wins / n, losses / n, (n - wins - losses) / n], size=resamples
    )
    deltas = 100 * (counts[:, 0] - counts[:, 1]) / n
    low, high = np.percentile(deltas, [2.5, 97.5])

    return Comparison(
        n=n,
        ex_a=100 * sum(a) / n,
        ex_b=100 * sum(b) / n,
        delta=100 * (wins - losses) / n,
        ci_low=float(low),
        ci_high=float(high),
        wins=wins,
        losses=losses,
        p_value=float(binomtest(wins, wins + losses).pvalue) if wins + losses else 1.0,
    )
