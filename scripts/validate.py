"""Proves the engine is calibrated: run thousands of experiments with a known answer.

    python -m scripts.validate      # writes docs/validation.json, shown in the app
"""
import json
from pathlib import Path

import numpy as np

from abkit.power import n_proportion
from abkit.simulate import experiment, peeking
from abkit.stats import cuped, ratio_metric, two_proportions, welch

OUT = Path(__file__).resolve().parents[1] / "docs" / "validation.json"


def run(sims: int = 5000, seed: int = 11) -> dict:
    rng = np.random.default_rng(seed)
    fp = {"two-proportion z-test": 0, "Welch t-test": 0, "CUPED": 0, "delta method (ratio)": 0, "naive ratio z-test": 0}
    cover, removed = 0, []
    n, true = 2000, 1.5
    for _ in range(sims):
        a, b = rng.binomial(n, 0.1, 2)
        fp["two-proportion z-test"] += two_proportions(a, n, b, n).p_value < 0.05
        g = rng.gamma(2, 1, 2 * n)                       # stable user propensity
        x, y = g * rng.gamma(3, 3, 2 * n), g * rng.gamma(3, 3, 2 * n)
        fp["Welch t-test"] += welch(y[:n], y[n:]).p_value < 0.05
        e, r = cuped(y[:n], x[:n], y[n:], x[n:])
        fp["CUPED"] += e.p_value < 0.05
        removed.append(r)
        e, _ = cuped(y[:n], x[:n], y[n:] + true, x[n:])
        cover += e.ci_low <= true <= e.ci_high
        den = 1 + rng.poisson(4 * g)
        num = rng.binomial(den, np.clip(0.1 * g, 0, 1))   # click rate differs by user
        fp["delta method (ratio)"] += ratio_metric(num[:n], den[:n], num[n:], den[n:]).p_value < 0.05
        fp["naive ratio z-test"] += two_proportions(num[:n].sum(), den[:n].sum(), num[n:].sum(), den[n:].sum()).p_value < 0.05
    size = n_proportion(0.1, 0.1)
    c, t = rng.binomial(size, 0.10, sims), rng.binomial(size, 0.11, sims)
    power = np.mean([two_proportions(i, size, j, size).p_value < 0.05 for i, j in zip(c, t)])
    aa, ab = peeking(sims=sims), peeking(sims=sims, users=20_000, lift=0.15)
    demo = experiment()
    d, k = demo[demo.variant == "treatment"], demo[demo.variant == "control"]
    _, demo_removed = cuped(k.revenue, k.pre_revenue, d.revenue, d.pre_revenue)
    return {"simulations": sims,
            "false_positive_rate": {k: round(v / sims, 4) for k, v in fp.items()},
            "ci_coverage_cuped": round(cover / sims, 4),
            "power_target": 0.8, "power_achieved": round(float(power), 4), "power_n_per_arm": size,
            "cuped_variance_removed": round(float(np.mean(removed)), 4),
            "cuped_variance_removed_demo": round(demo_removed, 4),
            "peeking_20_looks_no_effect": {k: round(v, 4) for k, v in aa.items() if k != "example"},
            "peeking_20_looks_real_effect": {k: round(v, 4) for k, v in ab.items() if k != "example"}}


if __name__ == "__main__":
    res = run()
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
