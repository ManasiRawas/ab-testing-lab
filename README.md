# Experiment Lab: A/B testing tool

**[Open the live app](https://manasi-experiment-lab.streamlit.app)** · [![CI](https://github.com/ManasiRawas/ab-testing-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/ManasiRawas/ab-testing-lab/actions/workflows/ci.yml)

**Size a test, read the result correctly, and get a clear decision: ship, do not ship, or invalid.** A tested statistics engine (`abkit`) with a Streamlit app on top.

![analyse](docs/analyse.png)

## What it does

| Step | Method |
|---|---|
| Plan | Sample size, minimum detectable effect and run time in full weeks. CUPED savings and several arms included |
| Trust check | Sample-ratio-mismatch test. If the split is broken, the result is **INVALID** and nothing else is read |
| Measure | Two-proportion z-test, Welch t-test, **delta method** for ratio metrics, **CUPED** variance reduction |
| Monitor | **Mixture SPRT**: p-values and intervals that stay valid however often you look |
| Decide | Primary metric + guardrails with an allowed harm + Holm-corrected segments, turned into one verdict by fixed rules |
| Explain | Bayesian read-out: chance of being better and expected loss |

## Is the engine right?

`python -m scripts.validate` runs 5,000 simulated experiments where the true answer is known.

| Check | Result | Target |
|---|---|---|
| False positives: z-test / Welch / CUPED / delta method | 5.2% / 5.5% / 5.2% / 5.2% | 5% |
| False positives when a ratio metric is tested the naive way | **32.1%** | 5% |
| CUPED interval coverage | 94.8% | 95% |
| Power at the planned sample size | 79.7% | 80% |
| False positives when peeking 20 times: z-test / mSPRT | **24.2%** / 0.7% | at most 5% |

With a real 15% lift, the mSPRT finds it in 98% of tests and stops after 44% of the planned sample on average. The price is less power when the effect is small.

![peeking](docs/peeking.png)

## Design choices

- **Theta for CUPED comes from within-arm variation**, so a real treatment effect cannot leak into the adjustment.
- **One row per user is enforced.** Repeated users make variance look smaller than it is, so the tool refuses the file.
- **"No decision" is not "no effect".** The wording says so, because it is the most common misreading.
- Results are checked against `scipy` and `statsmodels` in the tests, and the ratio test against a bootstrap.

## Run it

```bash
pip install -r requirements-dev.txt
streamlit run app.py
pytest -q
```

Your own data: a CSV with one row per user, a variant column and numeric metrics.

**Limits:** demo experiments are simulated. The app handles two arms at a time. Interference between users (marketplaces, social products) needs cluster or switchback designs, which are not covered.

---
Built by **Manasi Rawas** · [LinkedIn](https://linkedin.com/in/manasi-rawas-analytics) · [GitHub](https://github.com/ManasiRawas)
