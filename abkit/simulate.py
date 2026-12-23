"""Synthetic experiments with a known true effect, used by the demo and to validate the engine."""
from __future__ import annotations

import numpy as np
import pandas as pd


def experiment(n: int = 40_000, lift: float = 0.06, mobile_extra: float = 0.05, latency_ms: float = 12.0,
               broken_split: bool = False, seed: int = 7) -> pd.DataFrame:
    """A checkout test. Users have a stable propensity that drives both pre-period and in-test behaviour."""
    rng = np.random.default_rng(seed)
    treat = rng.random(n) < 0.5
    device = rng.choice(["mobile", "desktop", "tablet"], n, p=[0.58, 0.34, 0.08])
    country = rng.choice(["IN", "DE", "UK", "US"], n, p=[0.3, 0.2, 0.2, 0.3])
    prop = rng.gamma(2.0, 0.5, n)
    base = np.clip(0.11 * prop * np.where(device == "mobile", 0.85, 1.2), 0, 0.9)
    p = np.clip(base * (1 + treat * (lift + mobile_extra * (device == "mobile"))), 0, 0.95)
    conv = rng.random(n) < p
    df = pd.DataFrame({
        "user_id": np.arange(1, n + 1), "variant": np.where(treat, "treatment", "control"),
        "device": device, "country": country,
        "pre_revenue": (rng.gamma(2, 9, n) * prop).round(2),
        "converted": conv.astype(int)})
    spend = rng.gamma(2, 9, n) * prop                       # browsing spend unrelated to checkout
    df["revenue"] = (spend + conv * rng.gamma(4, 5, n)).round(2)
    df["page_views"] = 1 + rng.poisson(5 * prop)
    df["support_clicks"] = rng.binomial(df["page_views"], 0.03)
    df["latency_ms"] = (rng.lognormal(6.0, 0.25, n) + treat * latency_ms).round(0)
    if broken_split:                                       # e.g. a redirect that loses some treated users
        df = df[~(treat & (rng.random(n) < 0.06))]
    return df.reset_index(drop=True)


def peeking(sims: int = 1000, users: int = 10_000, looks: int = 20, base: float = 0.10, lift: float = 0.0,
            alpha: float = 0.05, seed: int = 1) -> dict:
    """Share of tests called significant: looking once, peeking with a z-test, and peeking with the mSPRT."""
    from scipy.stats import norm

    from .sequential import monitor

    rng = np.random.default_rng(seed)
    per = users // looks
    n = per * np.arange(1, looks + 1)
    c = rng.binomial(per, base, (sims, looks)).cumsum(1) / n
    t = rng.binomial(per, base * (1 + lift), (sims, looks)).cumsum(1) / n
    d = t - c
    se = np.sqrt(np.maximum(c * (1 - c) + t * (1 - t), 1e-9) / n)
    p_fixed = 2 * norm.sf(np.abs(d) / se)
    p_seq = np.array([monitor(d[i], se[i], tau=0.1 * base)[0] for i in range(sims)])
    stop = np.where((p_seq < alpha).any(1), (p_seq < alpha).argmax(1), looks - 1)
    return {"look_once": float((p_fixed[:, -1] < alpha).mean()),
            "peek_z_test": float((p_fixed < alpha).any(1).mean()),
            "peek_msprt": float((p_seq < alpha).any(1).mean()),
            "msprt_avg_sample": float(n[stop].mean() / users),
            "example": {"n": n.tolist(), "p_fixed": p_fixed[0].tolist(), "p_seq": p_seq[0].tolist()}}
