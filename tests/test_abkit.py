import numpy as np
import pandas as pd
import pytest
from scipy import stats as sps
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.power import TTestIndPower
from statsmodels.stats.proportion import proportions_ztest

from abkit import bayes
from abkit.analysis import Metric, analyse
from abkit.power import days_needed, mde_proportion, n_mean, n_proportion
from abkit.sequential import monitor, msprt
from abkit.simulate import experiment, peeking
from abkit.stats import adjust, cuped, ratio_metric, srm_check, two_proportions, welch


# ---- checked against scipy / statsmodels
def test_z_test_matches_statsmodels():
    e = two_proportions(500, 5000, 570, 5000)
    assert e.p_value == pytest.approx(proportions_ztest([570, 500], [5000, 5000])[1], rel=1e-9)


def test_welch_matches_scipy():
    rng = np.random.default_rng(0)
    a, b = rng.normal(10, 2, 400), rng.normal(10.4, 4, 300)
    r = sps.ttest_ind(b, a, equal_var=False)
    e = welch(a, b)
    assert e.p_value == pytest.approx(r.pvalue, rel=1e-9)
    assert (e.ci_low, e.ci_high) == pytest.approx(tuple(r.confidence_interval()), rel=1e-9)


def test_corrections_match_statsmodels():
    p = [0.01, 0.04, 0.03, 0.005, 0.5]
    assert adjust(p, "holm") == pytest.approx(multipletests(p, method="holm")[1])
    assert adjust(p, "bh") == pytest.approx(multipletests(p, method="fdr_bh")[1])


def test_mean_sample_size_matches_statsmodels():
    assert n_mean(10, 1) == pytest.approx(TTestIndPower().solve_power(0.1, power=0.8, alpha=0.05), rel=0.01)


# ---- behaviour
def test_sizing_round_trip_and_cuped_saving():
    n = n_proportion(0.1, 0.05)
    assert mde_proportion(0.1, n) == pytest.approx(0.05, abs=1e-4)
    assert n_mean(10, 1, cuped_corr=0.7) == pytest.approx(n_mean(10, 1) * 0.51, rel=0.01)
    assert days_needed(1000, 2, 300) == 7


def test_sizing_rejects_impossible_input():
    with pytest.raises(ValueError):
        n_proportion(0.9, 0.5)


def test_srm():
    assert srm_check({"control": 5000, "treatment": 5050})["ok"]
    assert not srm_check({"control": 5000, "treatment": 5500})["ok"]
    assert srm_check({"control": 9000, "treatment": 1000}, {"control": 0.9, "treatment": 0.1})["ok"]


def test_cuped_is_unbiased_and_tighter():
    rng = np.random.default_rng(3)
    x = rng.normal(50, 10, 20000)
    y = x + rng.normal(0, 5, 20000)
    y[10000:] += 1
    e, removed = cuped(y[:10000], x[:10000], y[10000:], x[10000:])
    assert e.diff == pytest.approx(1, abs=0.25)
    assert 0.75 < removed < 0.85          # r^2 = 100 / 125
    assert e.se < welch(y[:10000], y[10000:]).se / 2


def test_ratio_metric_matches_bootstrap():
    rng = np.random.default_rng(5)
    d = 1 + rng.poisson(5, 4000)
    n = rng.binomial(d, 0.2)
    e = ratio_metric(n[:2000], d[:2000], n[2000:], d[2000:])
    boots = []
    for _ in range(400):
        i, j = rng.integers(0, 2000, 2000), rng.integers(2000, 4000, 2000)
        boots.append(n[j].sum() / d[j].sum() - n[i].sum() / d[i].sum())
    assert e.se == pytest.approx(np.std(boots), rel=0.12)


def test_msprt_interval_and_p_value_agree():
    for d in (0.0, 0.01, 0.02, 0.03, 0.05):
        p, lo, hi = msprt(d, 0.01, 0.02)
        assert (p < 0.05) == (lo > 0 or hi < 0)
    assert (np.diff(monitor([0.01, 0.03, 0.0], [0.01] * 3, 0.02)[0]) <= 0).all()


def test_peeking_inflates_z_test_but_not_msprt():
    r = peeking(sims=600)
    assert r["peek_z_test"] > 0.15
    assert r["peek_msprt"] < 0.05


def test_bayes_agrees_with_large_sample_test():
    b = bayes.conversion(500, 5000, 570, 5000)
    e = two_proportions(500, 5000, 570, 5000)
    assert b["prob_better"] == pytest.approx(1 - e.p_value / 2, abs=0.005)
    assert b["loss_if_ship"] < b["loss_if_hold"]


# ---- decisions
def test_decisions():
    good = experiment(lift=0.15)
    assert analyse(good, Metric("converted")).decision == "SHIP"
    assert analyse(experiment(broken_split=True), Metric("converted")).decision == "INVALID"
    assert analyse(experiment(lift=-0.2, mobile_extra=0), Metric("converted")).decision == "DO NOT SHIP"
    slow = experiment(lift=0.15, latency_ms=60)
    r = analyse(slow, Metric("converted"), [Metric("latency_ms", higher_is_better=False, max_harm=0.05)])
    assert r.decision == "DO NOT SHIP" and r.guardrails[0]["status"] == "breached"


def test_repeated_users_are_rejected():
    df = experiment(n=500)
    with pytest.raises(ValueError, match="one row per user"):
        analyse(pd.concat([df, df]), Metric("converted"))


def test_segments_are_corrected():
    r = analyse(experiment(), Metric("converted"), segment="device")
    assert (r.segments.p_holm >= r.segments.p_value).all() and len(r.segments) == 3
