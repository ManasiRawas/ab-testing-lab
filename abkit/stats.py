"""Statistical tests. Every test returns the same `Effect` object so results are comparable."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import chi2, norm
from scipy.stats import t as tdist


@dataclass(frozen=True)
class Effect:
    control: float
    treatment: float
    diff: float
    se: float
    ci_low: float
    ci_high: float
    p_value: float
    n_control: int
    n_treatment: int
    method: str

    @property
    def lift(self) -> float:
        return self.diff / self.control if self.control else float("nan")

    @property
    def lift_ci(self) -> tuple[float, float]:
        """Difference interval divided by the control mean (treats the control mean as fixed)."""
        if not self.control:
            return float("nan"), float("nan")
        a, b = self.ci_low / self.control, self.ci_high / self.control
        return min(a, b), max(a, b)

    @property
    def significant(self) -> bool:
        return self.ci_low > 0 or self.ci_high < 0


def srm_check(counts: dict[str, int], expected: dict[str, float] | None = None, threshold: float = 0.001) -> dict:
    """Sample-ratio mismatch: chi-square test that traffic split as designed.
    A failure means assignment or logging is broken and the results should not be read."""
    names = list(counts)
    obs = np.array([counts[n] for n in names], float)
    share = np.array([(expected or {}).get(n, 1.0) for n in names], float)
    exp = share / share.sum() * obs.sum()
    stat = float(((obs - exp) ** 2 / exp).sum())
    p = float(chi2.sf(stat, len(names) - 1))
    return {"p_value": p, "ok": p >= threshold, "observed": dict(zip(names, obs.astype(int).tolist())),
            "expected": dict(zip(names, exp.round(1).tolist()))}


def two_proportions(x_c: int, n_c: int, x_t: int, n_t: int, alpha: float = 0.05) -> Effect:
    """Two-proportion z-test: pooled SE for the p-value, unpooled for the interval."""
    p_c, p_t = x_c / n_c, x_t / n_t
    pool = (x_c + x_t) / (n_c + n_t)
    se0 = np.sqrt(pool * (1 - pool) * (1 / n_c + 1 / n_t))
    se = np.sqrt(p_c * (1 - p_c) / n_c + p_t * (1 - p_t) / n_t)
    d = p_t - p_c
    p = 2 * norm.sf(abs(d) / se0) if se0 > 0 else 1.0
    z = norm.ppf(1 - alpha / 2)
    return Effect(p_c, p_t, d, float(se), d - z * se, d + z * se, float(p), n_c, n_t, "two-proportion z-test")


def welch(c, t, alpha: float = 0.05, method: str = "Welch t-test") -> Effect:
    """Difference in means without assuming equal variances."""
    c, t = np.asarray(c, float), np.asarray(t, float)
    vc, vt = c.var(ddof=1) / len(c), t.var(ddof=1) / len(t)
    se = np.sqrt(vc + vt)
    d = t.mean() - c.mean()
    df = (vc + vt) ** 2 / (vc ** 2 / (len(c) - 1) + vt ** 2 / (len(t) - 1)) if se > 0 else 1
    p = 2 * tdist.sf(abs(d) / se, df) if se > 0 else 1.0
    q = tdist.ppf(1 - alpha / 2, df)
    return Effect(c.mean(), t.mean(), d, float(se), d - q * se, d + q * se, float(p), len(c), len(t), method)


def ratio_metric(num_c, den_c, num_t, den_t, alpha: float = 0.05) -> Effect:
    """Ratio of sums (e.g. clicks / page views) when users are randomised but the denominator varies.
    The delta method accounts for the correlation between numerator and denominator within a user."""
    def arm(n, d):
        n, d = np.asarray(n, float), np.asarray(d, float)
        r = n.sum() / d.sum()
        resid = n - r * d                      # linearisation of the ratio
        return r, resid.var(ddof=1) / (len(n) * d.mean() ** 2), len(n)

    rc, vc, nc = arm(num_c, den_c)
    rt, vt, nt = arm(num_t, den_t)
    se, d = np.sqrt(vc + vt), rt - rc
    z = norm.ppf(1 - alpha / 2)
    return Effect(rc, rt, d, float(se), d - z * se, d + z * se, float(2 * norm.sf(abs(d) / se)), nc, nt,
                  "delta method (ratio)")


def cuped(y_c, x_c, y_t, x_t, alpha: float = 0.05) -> tuple[Effect, float]:
    """CUPED: subtract the part of the metric explained by pre-experiment behaviour.
    Returns the effect and the share of variance removed. x MUST be measured before assignment."""
    y_c, x_c, y_t, x_t = (np.asarray(a, float) for a in (y_c, x_c, y_t, x_t))
    x = np.concatenate([x_c, x_t])
    if x.var() == 0:
        return welch(y_c, y_t, alpha), 0.0
    # theta from within-arm variation, so a real treatment effect does not leak into it
    xr = np.concatenate([x_c - x_c.mean(), x_t - x_t.mean()])
    yr = np.concatenate([y_c - y_c.mean(), y_t - y_t.mean()])
    theta = (xr @ yr) / (xr @ xr)
    a_c, a_t = y_c - theta * (x_c - x.mean()), y_t - theta * (x_t - x.mean())
    before = y_c.var(ddof=1) / len(y_c) + y_t.var(ddof=1) / len(y_t)
    after = a_c.var(ddof=1) / len(a_c) + a_t.var(ddof=1) / len(a_t)
    return welch(a_c, a_t, alpha, "CUPED + Welch t-test"), float(1 - after / before)


def adjust(p_values: list[float], method: str = "holm") -> list[float]:
    """Multiple-comparison correction: 'holm' (family-wise error) or 'bh' (false discovery rate)."""
    p = np.asarray(p_values, float)
    m, order = len(p), np.argsort(p)
    if method == "holm":
        adj = np.maximum.accumulate(p[order] * (m - np.arange(m)))
    elif method == "bh":
        adj = np.minimum.accumulate((p[order] * m / np.arange(1, m + 1))[::-1])[::-1]
    else:
        raise ValueError(f"Unknown method {method!r}")
    out = np.empty(m)
    out[order] = np.minimum(adj, 1)
    return out.tolist()


def winsorise(s: pd.Series, q: float = 0.99) -> pd.Series:
    """Cap extreme values at one shared quantile (computed across all arms, never per arm)."""
    return s.clip(upper=s.quantile(q))
