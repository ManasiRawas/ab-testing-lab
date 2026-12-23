"""Experiment Lab - plan, analyse and stress-test A/B tests.   streamlit run app.py"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from abkit.analysis import Metric, analyse, infer_kind
from abkit.power import days_needed, mde_mean, mde_proportion, n_mean, n_proportion
from abkit.simulate import experiment, peeking
from ui import BAD, BLUE, GOOD, MUTED, NEUTRAL, ORANGE, WARN, header, ref_line, show, style

st.set_page_config(page_title="Experiment Lab", page_icon="🧪", layout="wide")
header("Experiment Lab", "Size a test, read it correctly, and see why peeking breaks it.", "ab-testing-lab")
plan, read, peek, proof = st.tabs(["Plan a test", "Analyse results", "Why peeking fails", "Is the engine right?"])
COLOR = {"SHIP": GOOD, "SHIP WITH CARE": WARN, "DO NOT SHIP": BAD, "INVALID": BAD, "NO DECISION": NEUTRAL}

with plan:
    l, r = st.columns([1, 2], gap="large")
    with l:
        kind = st.radio("Primary metric", ["Conversion rate", "Average per user"], horizontal=True)
        if kind == "Conversion rate":
            base = st.number_input("Current conversion rate (%)", 0.1, 95.0, 10.0, 0.5) / 100
            mde = st.number_input("Smallest lift worth detecting (relative %)", 0.5, 200.0, 5.0, 0.5) / 100
        else:
            mean = st.number_input("Current average", 0.01, 1e6, 40.0)
            sd = st.number_input("Standard deviation", 0.01, 1e6, 35.0)
            mde = st.number_input("Smallest lift worth detecting (relative %)", 0.5, 200.0, 5.0, 0.5, key="mde2") / 100
            corr = st.slider("Correlation with pre-test behaviour (CUPED)", 0.0, 0.95, 0.5, 0.05)
        daily = st.number_input("Eligible users per day", 10, 10_000_000, 4000, 100)
        arms = st.slider("Arms, including control", 2, 5, 2)
        power = st.select_slider("Power", [0.7, 0.8, 0.9, 0.95], 0.8)
        alpha = st.select_slider("Significance level", [0.01, 0.05, 0.1], 0.05)
    with r:
        a = alpha / (arms - 1)                        # Bonferroni across treatment arms
        try:
            if kind == "Conversion rate":
                n = n_proportion(base, mde, a, power)
            else:
                n = n_mean(sd, mean * mde, a, power, cuped_corr=corr)
            days = days_needed(n, arms, daily)
            c = st.columns(3)
            c[0].metric("Users per arm", f"{n:,}")
            c[1].metric("Total users", f"{n * arms:,}")
            c[2].metric("Run time", f"{days} days", help="Rounded up to full weeks")
            if kind != "Conversion rate" and corr:
                st.info(f"CUPED removes {corr ** 2:.0%} of the variance. Without it you would need "
                        f"{n_mean(sd, mean * mde, a, power):,} users per arm.")
            if days > 56:
                st.warning("Longer than 8 weeks. Consider a bigger change, a more sensitive metric or CUPED.")
            weeks = np.arange(1, 13)
            per_arm = weeks * 7 * daily / arms
            if kind == "Conversion rate":
                y = [mde_proportion(base, int(k), a, power) for k in per_arm]
            else:
                y = [mde_mean(sd, int(k), a, power, corr) / mean for k in per_arm]
            f = go.Figure(go.Scatter(x=weeks, y=y, mode="lines+markers", line=dict(color=BLUE, width=2),
                                     hovertemplate="Week %{x}: %{y:.1%}<extra></extra>"))
            f.add_hline(y=mde, line_dash="dot", line_color=MUTED, annotation_text="your target")
            f.update_layout(title="Smallest detectable lift by run time")
            f.update_yaxes(tickformat=".0%", rangemode="tozero")
            show(style(f, x="Weeks", legend=False))
            if arms > 2:
                st.caption(f"Each treatment is tested at {a:.3f} to keep the overall error rate at {alpha}.")
        except ValueError as e:
            st.error(str(e))

with read:
    source = st.radio("Data", ["Demo: checkout test", "Demo: slower page", "Demo: broken split", "Upload CSV"], horizontal=True)
    if source == "Upload CSV":
        up = st.file_uploader("One row per user, with a variant column", type="csv")
        df = pd.read_csv(up) if up else None
    else:
        df = experiment(lift=0.10, latency_ms=45 if "slower" in source else 6, broken_split="broken" in source)
        st.caption("Simulated data with a known true effect. Revenue has a pre-test version, so CUPED can be used.")
    if df is not None:
        cols = list(df.columns)
        num = [c for c in df.select_dtypes("number").columns if c != "user_id"]
        text = [c for c in cols if c not in num and c != "user_id"]
        demo = source != "Upload CSV"
        pick = lambda options, v: options.index(v) if v in options else 0
        c = st.columns(4)
        var = c[0].selectbox("Variant column", text or cols, pick(text or cols, "variant"))
        levels = sorted(df[var].dropna().astype(str).unique())
        df[var] = df[var].astype(str)
        ctrl = c[1].selectbox("Control", levels, pick(levels, "control"))
        rest = [x for x in levels if x != ctrl]
        trt = c[2].selectbox("Treatment", rest)
        prim = c[3].selectbox("Primary metric", num, pick(num, "converted"))
        c = st.columns(4)
        pre_opts = ["None"] + [x for x in num if x != prim]
        pre = c[0].selectbox("Pre-test covariate (CUPED)", pre_opts, pick(pre_opts, "pre_revenue") if prim == "revenue" else 0)
        g_opts = [x for x in num if x != prim]
        guards = c[1].multiselect("Guardrails (lower is better)", g_opts, ["latency_ms"] if demo and "latency_ms" in g_opts else [])
        harm = c[2].number_input("Allowed guardrail harm (%)", 0.0, 50.0, 5.0) / 100
        segs = ["None"] + [x for x in text if x != var]
        seg = c[3].selectbox("Segment", segs, pick(segs, "device"))
        if trt is None:
            st.error("The variant column needs at least two values.")
            st.stop()
        try:
            unit = "user_id" if "user_id" in df else None
            rep = analyse(df, Metric(prim, pre=None if pre == "None" else pre),
                          [Metric(g, higher_is_better=False, max_harm=harm) for g in guards],
                          None if seg == "None" else seg, var, ctrl, trt, unit)
        except ValueError as e:
            st.error(str(e))
            st.stop()
        color = COLOR[rep.decision]
        st.markdown(f"<div style='border-left:6px solid {color};padding:10px 18px;background:#f6f7f9;margin:8px 0 14px'>"
                    f"<b style='font-size:1.35rem;color:{color}'>{rep.decision}</b><br>{'<br>'.join(rep.reasons)}</div>",
                    unsafe_allow_html=True)
        e = rep.primary
        pct = infer_kind(df[prim]) == "conversion"
        fmt = (lambda v: f"{v:.2%}") if pct else (lambda v: f"{v:,.2f}")
        m = st.columns(5)
        m[0].metric("Control", fmt(e.control), f"{e.n_control:,} users", delta_color="off", delta_arrow="off")
        m[1].metric("Treatment", fmt(e.treatment), f"{e.n_treatment:,} users", delta_color="off", delta_arrow="off")
        m[2].metric("Lift", f"{e.lift:+.2%}")
        m[3].metric("Chance it is better", f"{rep.bayes['prob_better']:.1%}")
        m[4].metric("Traffic split", "OK" if rep.srm["ok"] else "Broken", f"p = {rep.srm['p_value']:.2g}", delta_color="off", delta_arrow="off")
        st.caption(f"Method: {e.method}" + (f" · CUPED removed {rep.variance_removed:.0%} of the variance" if rep.variance_removed else ""))
        rows = [("All users", e.lift, *e.lift_ci)] + [(s.segment, s.lift, s.ci_low, s.ci_high) for s in rep.segments.itertuples()]
        f = go.Figure(go.Scatter(x=[r[1] for r in rows], y=[r[0] for r in rows], mode="markers",
                                 marker=dict(size=11, color=[BLUE] + [ORANGE] * (len(rows) - 1)),
                                 error_x=dict(type="data", symmetric=False, array=[r[3] - r[1] for r in rows],
                                              arrayminus=[r[1] - r[2] for r in rows], color=MUTED, thickness=2),
                                 hovertemplate="%{y}: %{x:+.2%}<extra></extra>"))
        f.add_vline(x=0, line_color=MUTED, line_dash="dot")
        f.update_layout(title="Lift with 95% confidence interval")
        f.update_xaxes(tickformat="+.0%")
        f.update_yaxes(autorange="reversed")
        show(style(f, 130 + 52 * len(rows), legend=False))
        if len(rep.segments):
            st.markdown("**Segments** (p-values Holm-corrected; treat as ideas for the next test)")
            st.dataframe(rep.segments.style.format({k: "{:+.2%}" for k in ("lift", "ci_low", "ci_high")} |
                                                   {"control": "{:.4g}", "treatment": "{:.4g}", "p_value": "{:.4f}", "p_holm": "{:.4f}"}),
                         hide_index=True, width="stretch")
        if rep.guardrails:
            st.markdown("**Guardrails**")
            st.dataframe(pd.DataFrame(rep.guardrails).style.format({k: "{:+.2%}" for k in ("lift", "ci_low", "ci_high")} |
                                                                  {"allowed_harm": "{:.0%}", "control": "{:.2f}", "treatment": "{:.2f}"}),
                         hide_index=True, width="stretch")

with peek:
    st.markdown("Checking a normal p-value every day and stopping at the first p < 0.05 creates false winners. "
                "The **mixture SPRT** gives p-values that stay valid at every look.")
    c = st.columns(3)
    looks = c[0].slider("Times you check the result", 2, 50, 20)
    true = c[1].slider("True lift (%)", 0, 30, 0) / 100
    users = c[2].select_slider("Users per arm", [2000, 5000, 10_000, 20_000, 50_000], 10_000)
    r = st.cache_data(peeking)(sims=800, users=users, looks=looks, lift=true)
    names = ["Look once at the end", "Peek with a z-test", "Peek with mSPRT"]
    vals = [r["look_once"], r["peek_z_test"], r["peek_msprt"]]
    f = go.Figure(go.Bar(x=vals, y=names, orientation="h", width=0.5, text=[f"{v:.1%}" for v in vals], textposition="outside",
                         marker=dict(color=[NEUTRAL, ORANGE, BLUE], cornerradius=4), hovertemplate="%{y}: %{x:.1%}<extra></extra>"))
    if not true:
        ref_line(f, 0.05, "5% limit")
    f.update_layout(title="False positives: tests called a winner with no real effect" if not true else "Power: tests that find the real effect")
    f.update_xaxes(tickformat=".0%", range=[0, max(vals) * 1.2 + 0.02])
    f.update_yaxes(autorange="reversed")
    show(style(f, 260, legend=False))
    if true:
        st.success(f"mSPRT stops after {r['msprt_avg_sample']:.0%} of the planned sample on average.")
    ex = r["example"]
    f = go.Figure([go.Scatter(x=ex["n"], y=ex["p_fixed"], name="z-test p-value", line=dict(color=ORANGE, width=2)),
                   go.Scatter(x=ex["n"], y=ex["p_seq"], name="mSPRT p-value", line=dict(color=BLUE, width=2))])
    f.add_hline(y=0.05, line_dash="dot", line_color=MUTED)
    f.update_layout(title="One simulated test, look by look", hovermode="x unified")
    show(style(f, 300, x="Users per arm", y="p-value"))
    st.caption("800 simulated tests per setting.")

with proof:
    v = json.loads((Path(__file__).parent / "docs" / "validation.json").read_text())
    st.markdown(f"Each method was run on **{v['simulations']:,} simulated experiments** where the right answer is known.")
    fp = pd.Series(v["false_positive_rate"]).sort_values()
    f = go.Figure(go.Bar(x=fp.values, y=fp.index, orientation="h", width=0.55, text=[f"{x:.1%}" for x in fp], textposition="outside",
                         marker=dict(color=[ORANGE if "naive" in i else BLUE for i in fp.index], cornerradius=4)))
    ref_line(f, 0.05, "target 5%")
    f.update_layout(title="False-positive rate with no true effect")
    f.update_xaxes(tickformat=".0%", range=[0, fp.max() * 1.2])
    show(style(f, 300, legend=False))
    c = st.columns(3)
    c[0].metric("CUPED interval coverage", f"{v['ci_coverage_cuped']:.1%}", "target 95%", delta_color="off", delta_arrow="off")
    c[1].metric("Power achieved", f"{v['power_achieved']:.1%}", "target 80%", delta_color="off", delta_arrow="off")
    c[2].metric("Variance removed by CUPED", f"{v['cuped_variance_removed']:.0%}", "in this simulation", delta_color="off", delta_arrow="off")
    st.markdown("The naive test on a ratio metric (such as clicks per page view) treats every page view as independent. "
                "Page views from one user are not, so it produces far too many false winners. The delta method fixes this.")
