"""Bayesian read-out: probability of being better and expected loss."""
from __future__ import annotations

import numpy as np

from .stats import Effect


def conversion(x_c: int, n_c: int, x_t: int, n_t: int, prior=(1, 1), draws: int = 200_000, seed: int = 0) -> dict:
    """Beta-binomial posterior."""
    rng = np.random.default_rng(seed)
    a, b = prior
    c = rng.beta(a + x_c, b + n_c - x_c, draws)
    t = rng.beta(a + x_t, b + n_t - x_t, draws)
    return _summary(c, t)


def from_effect(e: Effect, draws: int = 200_000, seed: int = 0) -> dict:
    """Normal approximation with a flat prior, for means and ratios."""
    d = np.random.default_rng(seed).normal(e.diff, e.se, draws)
    return _summary(np.zeros(draws) + e.control, e.control + d)


def _summary(c: np.ndarray, t: np.ndarray) -> dict:
    d = t - c
    return {"prob_better": float((d > 0).mean()),
            "loss_if_ship": float(np.maximum(-d, 0).mean()),     # expected regret of shipping
            "loss_if_hold": float(np.maximum(d, 0).mean()),
            "ci": tuple(np.quantile(d, [0.025, 0.975]).tolist())}
