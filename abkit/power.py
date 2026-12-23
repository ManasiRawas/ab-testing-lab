"""Experiment sizing: sample size, minimum detectable effect and run time."""
from __future__ import annotations

import math

from scipy.optimize import brentq
from scipy.stats import norm


def _z(alpha: float, power: float) -> float:
    return norm.ppf(1 - alpha / 2) + norm.ppf(power)


def n_proportion(baseline: float, mde_rel: float, alpha: float = 0.05, power: float = 0.8, ratio: float = 1.0) -> int:
    """Control-arm sample size to detect a relative lift `mde_rel` on a conversion rate.
    `ratio` = treatment size / control size."""
    p2 = baseline * (1 + mde_rel)
    if not (0 < baseline < 1 and 0 < p2 < 1):
        raise ValueError("Baseline and baseline x (1 + MDE) must both be between 0 and 1.")
    if mde_rel == 0:
        raise ValueError("MDE must not be zero.")
    var = baseline * (1 - baseline) + p2 * (1 - p2) / ratio
    return math.ceil(_z(alpha, power) ** 2 * var / (p2 - baseline) ** 2)


def n_mean(sd: float, mde_abs: float, alpha: float = 0.05, power: float = 0.8, ratio: float = 1.0,
           cuped_corr: float = 0.0) -> int:
    """Control-arm sample size for a mean. CUPED with correlation r removes r^2 of the variance."""
    var = sd ** 2 * (1 - cuped_corr ** 2)
    return math.ceil(_z(alpha, power) ** 2 * var * (1 + 1 / ratio) / mde_abs ** 2)


def mde_proportion(baseline: float, n: int, alpha: float = 0.05, power: float = 0.8) -> float:
    """Smallest relative lift detectable with n users per arm."""
    hi = (1 - 1e-9) / baseline - 1
    f = lambda m: n_proportion(baseline, m, alpha, power) - n
    if f(hi * 0.999) > 0:
        return float("nan")
    return brentq(f, 1e-5, hi * 0.999, xtol=1e-6)


def mde_mean(sd: float, n: int, alpha: float = 0.05, power: float = 0.8, cuped_corr: float = 0.0) -> float:
    """Smallest absolute difference in means detectable with n users per arm."""
    return _z(alpha, power) * sd * math.sqrt((1 - cuped_corr ** 2) * 2 / n)


def days_needed(n_per_arm: int, arms: int, daily_users: int, traffic_share: float = 1.0) -> int:
    """Days to reach the sample size, rounded up to full weeks so weekday effects balance."""
    days = math.ceil(n_per_arm * arms / (daily_users * traffic_share))
    return math.ceil(days / 7) * 7
