"""
Always-valid inference (mixture SPRT).

A fixed-horizon p-value is only valid if you look once. The mixture SPRT gives p-values and
intervals that stay valid however often you look, so a test can be monitored daily and stopped early.
Mixing distribution on the effect: N(0, tau^2). tau tunes where the test is most sensitive; it never affects validity.
"""
from __future__ import annotations

import numpy as np


def msprt(diff, se, tau: float, alpha: float = 0.05):
    """Always-valid (p, ci_low, ci_high) for one look. Works on arrays."""
    diff, v = np.asarray(diff, float), np.asarray(se, float) ** 2
    t2 = tau ** 2
    log_lr = 0.5 * np.log(v / (v + t2)) + t2 * diff ** 2 / (2 * v * (v + t2))
    p = np.minimum(1.0, np.exp(-log_lr))
    half = np.sqrt(v * (v + t2) / t2 * (2 * np.log(1 / alpha) + np.log((v + t2) / v)))
    return p, diff - half, diff + half


def monitor(diffs, ses, tau: float, alpha: float = 0.05):
    """Running always-valid p-value over a sequence of looks (it can only go down)."""
    p, lo, hi = msprt(diffs, ses, tau, alpha)
    return np.minimum.accumulate(p), lo, hi
