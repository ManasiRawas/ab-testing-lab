"""Turns a user-level experiment table into a decision."""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from . import bayes
from .stats import Effect, adjust, cuped, ratio_metric, srm_check, two_proportions, welch, winsorise


@dataclass
class Metric:
    column: str
    kind: str = "auto"                  # conversion | mean | ratio | auto
    denominator: str | None = None      # ratio metrics
    pre: str | None = None              # pre-experiment covariate for CUPED
    higher_is_better: bool = True
    max_harm: float = 0.0               # guardrail: tolerated relative harm, e.g. 0.02
    winsor: float | None = None

    @property
    def name(self) -> str:
        return f"{self.column} / {self.denominator}" if self.denominator else self.column


@dataclass
class Report:
    srm: dict
    primary: Effect
    primary_metric: Metric
    bayes: dict
    variance_removed: float = 0.0
    guardrails: list[dict] = field(default_factory=list)
    segments: pd.DataFrame = field(default_factory=pd.DataFrame)
    decision: str = ""
    reasons: list[str] = field(default_factory=list)


def infer_kind(s: pd.Series) -> str:
    return "conversion" if set(pd.unique(s.dropna())) <= {0, 1} else "mean"


def measure(df: pd.DataFrame, m: Metric, variant: str, control: str, treatment: str,
            alpha: float = 0.05) -> tuple[Effect, float]:
    c, t = df[df[variant] == control], df[df[variant] == treatment]
    if len(c) < 2 or len(t) < 2:
        raise ValueError("Each arm needs at least two users.")
    if m.denominator:
        return ratio_metric(c[m.column], c[m.denominator], t[m.column], t[m.denominator], alpha), 0.0
    kind = infer_kind(df[m.column]) if m.kind == "auto" else m.kind
    if kind == "conversion" and not m.pre:
        return two_proportions(int(c[m.column].sum()), len(c), int(t[m.column].sum()), len(t), alpha), 0.0
    y = winsorise(df[m.column], m.winsor) if m.winsor else df[m.column]
    yc, yt = y.loc[c.index], y.loc[t.index]
    if m.pre:
        return cuped(yc, c[m.pre], yt, t[m.pre], alpha)
    return welch(yc, yt, alpha), 0.0


def analyse(df: pd.DataFrame, primary: Metric, guardrails: list[Metric] = (), segment: str | None = None,
            variant: str = "variant", control: str = "control", treatment: str = "treatment",
            unit: str | None = "user_id", split: dict[str, float] | None = None, alpha: float = 0.05) -> Report:
    df = df[df[variant].isin([control, treatment])].reset_index(drop=True)
    if unit and unit in df and df[unit].duplicated().any():
        raise ValueError(f"'{unit}' repeats: aggregate to one row per user first, or variance is understated.")
    srm = srm_check(df[variant].value_counts().reindex([control, treatment]).fillna(0).astype(int).to_dict(), split)
    eff, removed = measure(df, primary, variant, control, treatment, alpha)
    rep = Report(srm, eff, primary, bayes.from_effect(eff), removed)

    for g in guardrails:
        e, _ = measure(df, g, variant, control, treatment, alpha)
        lo, hi = e.lift_ci
        harm = -lo if g.higher_is_better else hi          # worst plausible relative harm
        sure = -hi if g.higher_is_better else lo          # harm we are confident about
        status = "breached" if sure > g.max_harm else "ok" if harm <= g.max_harm else "inconclusive"
        rep.guardrails.append({"metric": g.name, "control": e.control, "treatment": e.treatment, "lift": e.lift,
                               "ci_low": lo, "ci_high": hi, "allowed_harm": g.max_harm, "status": status})
    if segment:
        rows = []
        for s, part in df.groupby(segment, observed=True):
            if part[variant].value_counts().reindex([control, treatment]).fillna(0).min() < 30:
                continue
            e, _ = measure(part, primary, variant, control, treatment, alpha)
            rows.append({"segment": s, "users": len(part), "control": e.control, "treatment": e.treatment,
                         "lift": e.lift, "ci_low": e.lift_ci[0], "ci_high": e.lift_ci[1], "p_value": e.p_value})
        if rows:
            rep.segments = pd.DataFrame(rows)
            rep.segments["p_holm"] = adjust(rep.segments["p_value"].tolist())
    rep.decision, rep.reasons = decide(rep)
    return rep


def decide(r: Report) -> tuple[str, list[str]]:
    """Fixed decision rules, agreed before the test, so nobody argues with the result afterwards."""
    e, up = r.primary, r.primary_metric.higher_is_better
    lo, hi = e.lift_ci
    txt = f"{r.primary_metric.name}: {e.lift:+.2%} (95% CI {lo:+.2%} to {hi:+.2%}), p {f'= {e.p_value:.4f}' if e.p_value >= 0.0001 else '< 0.0001'}."
    if not r.srm["ok"]:
        return "INVALID", [f"Sample-ratio mismatch (p = {r.srm['p_value']:.2g}): the traffic split is broken. "
                           "Fix assignment or logging and rerun.", "Do not read the metrics below."]
    broken = [g["metric"] for g in r.guardrails if g["status"] == "breached"]
    good = e.significant and (e.diff > 0) == up
    bad = e.significant and (e.diff > 0) != up
    if bad:
        return "DO NOT SHIP", [txt, "The primary metric got significantly worse."]
    if broken:
        return "DO NOT SHIP", [txt, f"Guardrail breached: {', '.join(broken)}."]
    if good:
        unsure = [g["metric"] for g in r.guardrails if g["status"] == "inconclusive"]
        if unsure:
            return "SHIP WITH CARE", [txt, f"Harm on {', '.join(unsure)} cannot be ruled out: roll out in stages and watch it."]
        return "SHIP", [txt, "All guardrails are within their limits."]
    return "NO DECISION", [txt, "The interval includes zero. This is not proof of no effect: check whether the test had the power to see the lift you care about."]
