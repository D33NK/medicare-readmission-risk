"""Readmission risk dashboard.  Run:  streamlit run dashboard/app.py"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
ART, DATA = ROOT / "artifacts", ROOT / "data"

INK, STEEL, MUTED, RULE, ALERT, PAPER = "#1B2731", "#2E6A87", "#6B7780", "#D5DDDB", "#A8322D", "#F7F9F8"

st.set_page_config(page_title="Medicare readmission risk", layout="centered")
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Public+Sans:wght@400;500;700;800&display=swap');
html, body, [class*="css"], .stMarkdown, .stSlider, p, li, td, th {{ font-family: 'Public Sans', sans-serif; }}
h1, h2, h3 {{ font-family: 'Public Sans', sans-serif; color: {INK}; letter-spacing: -0.01em; }}
h1 {{ font-weight: 800; font-size: 2.1rem; line-height: 1.15; margin-bottom: .2rem; }}
h2 {{ font-weight: 700; font-size: 1.35rem; margin-top: 2.6rem; padding-top: 1.1rem;
      border-top: 1px solid {RULE}; }}
.lede {{ color: {MUTED}; font-size: 1.02rem; max-width: 62ch; line-height: 1.55; }}
.hero {{ font-size: 1.9rem; line-height: 1.3; font-weight: 500; color: {INK}; max-width: 30ch;
         margin: 1.4rem 0 .4rem; }}
.hero b {{ font-weight: 800; }}
.hero-sub {{ color: {MUTED}; font-size: 1rem; max-width: 62ch; }}
.stats {{ color: {INK}; font-size: .98rem; line-height: 1.7; max-width: 66ch; }}
.note {{ color: {MUTED}; font-size: .88rem; line-height: 1.5; max-width: 66ch; }}
.demo {{ border-left: 4px solid {ALERT}; padding: .6rem .9rem; background: #FBEFEE;
         color: {INK}; font-size: .92rem; margin-bottom: 1rem; }}
</style>""", unsafe_allow_html=True)


def layout(fig: go.Figure, height: int = 340, **kw) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=8, r=8, t=36, b=8), paper_bgcolor=PAPER, plot_bgcolor=PAPER,
        font=dict(family="Public Sans, sans-serif", color=INK, size=13), showlegend=False,
        title_font=dict(size=14), **kw)
    fig.update_xaxes(gridcolor=RULE, zerolinecolor=RULE, linecolor=RULE)
    fig.update_yaxes(gridcolor=RULE, zerolinecolor=RULE, linecolor=RULE)
    return fig


@st.cache_data
def load():
    m = json.loads((ART / "metrics.json").read_text())
    return (m, pd.read_csv(ART / "capture_curve.csv"), pd.read_csv(ART / "calibration_platt.csv"),
            pd.read_csv(ART / "calibration_raw.csv"), pd.read_csv(ART / "roc.csv"),
            pd.read_csv(ART / "feature_importance.csv"))


if not (ART / "metrics.json").exists():
    st.title("No model results yet")
    st.write("Run `make train` to create them, after `make bigquery` (real data) or `make demo` (offline).")
    st.stop()

m, capture, cal, cal_raw, roc, imp = load()
chosen = m["chosen_model"]
t = m["test"]["chosen_platt"]
b = m["bootstrap_auc"][chosen]

if m.get("data_source") != "bigquery":
    st.markdown('<div class="demo">These numbers come from offline demo data, not CMS. '
                'Run <code>make bigquery</code> then <code>make train</code> to see real results.</div>',
                unsafe_allow_html=True)

st.title("Who comes back within 30 days")
st.markdown(f'<p class="lede">A model that scores Medicare inpatients at discharge for 30-day '
            f'readmission risk, tested on {t["n"]:,} stays from patients it never saw in training. '
            f'Source: CMS DE-SynPUF claims (synthetic) in BigQuery.</p>', unsafe_allow_html=True)

# -------- the question a care team actually asks
pct = st.slider("Share of discharges your team can call", 1, 50, 10, format="%d%%")
row = capture.iloc[(capture["top_frac"] - pct / 100).abs().argmin()]
calls_per_hit = 1 / row["precision"]
random_calls = 1 / t["base_rate"]
st.markdown(
    f'<p class="hero">Calling the riskiest <b>{pct}%</b> of discharges reaches '
    f'<b>{row["recall"]:.0%}</b> of the patients who return within 30 days.</p>'
    f'<p class="hero-sub">One readmission reached every {calls_per_hit:.1f} calls, '
    f'against one every {random_calls:.1f} calling at random ({row["lift"]:.1f}x lift).</p>',
    unsafe_allow_html=True)

# -------- trust: discrimination and calibration
st.header("Can the probabilities be taken at face value?")
c1, c2 = st.columns(2)
with c1:
    hi = max(cal["obs_hi"].max(), cal["mean_pred"].max()) * 1.08
    f = go.Figure()
    f.add_trace(go.Scatter(x=[0, hi], y=[0, hi], mode="lines", line=dict(color=RULE, dash="dot")))
    f.add_trace(go.Scatter(x=cal_raw["mean_pred"], y=cal_raw["observed"], mode="markers",
                           marker=dict(color=PAPER, size=8, line=dict(color=MUTED, width=1.5)),
                           name="before recalibration"))
    f.add_trace(go.Scatter(x=cal["mean_pred"], y=cal["observed"], mode="markers+lines",
                           marker=dict(color=STEEL, size=9), line=dict(color=STEEL, width=1.5),
                           error_y=dict(type="data", symmetric=False, color=STEEL, thickness=1,
                                        array=cal["obs_hi"] - cal["observed"],
                                        arrayminus=cal["observed"] - cal["obs_lo"]),
                           name="after recalibration"))
    layout(f, title="Predicted vs observed, by risk decile",
           xaxis=dict(title="Mean predicted risk", tickformat=".0%", range=[0, hi]),
           yaxis=dict(title="Observed readmission rate", tickformat=".0%", range=[0, hi]))
    st.plotly_chart(f, width="stretch")
with c2:
    f = go.Figure()
    f.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=RULE, dash="dot")))
    f.add_trace(go.Scatter(x=roc["fpr"], y=roc["tpr"], mode="lines", line=dict(color=STEEL, width=2.5)))
    layout(f, title=f"ROC curve, AUC {b['auc']:.3f}",
           xaxis=dict(title="False positive rate", range=[0, 1]),
           yaxis=dict(title="True positive rate", range=[0, 1]))
    st.plotly_chart(f, width="stretch")

d = m["bootstrap_auc"].get("difference")
if d:
    comparison = (f'Gradient boosting minus logistic regression: {d["estimate"]:+.3f} AUC '
                  f'({d["ci_lo"]:+.3f} to {d["ci_hi"]:+.3f}); the {chosen} model was chosen on the validation split.')
else:
    comparison = f'Model: {chosen} regression. {m.get("gbm_status", "")}'.strip()
raw = m["test"]["chosen_uncalibrated"]
st.markdown(
    f'<p class="stats">AUC {b["auc"]:.3f} (95% CI {b["ci_lo"]:.3f} to {b["ci_hi"]:.3f}, resampling patients). '
    f'Brier score {t["brier"]:.4f}, a {t["brier_skill"]:.1%} improvement on predicting the base rate. '
    f'Before recalibration the model predicted {raw["mean_pred"]:.1%} readmissions against '
    f'{raw["base_rate"]:.1%} observed; after Platt scaling on validation patients, calibration slope is '
    f'{t["cal_slope"]:.2f} and intercept {t["cal_intercept"]:+.3f} (ideal: 1 and 0). {comparison}</p>',
    unsafe_allow_html=True)

# -------- drift
oot = m.get("out_of_time") or {}
if oot:
    st.header("What happens a year later")
    bu, au = oot["before_update"], oot["after_intercept_update"]
    oot_model = oot.get("model", chosen)
    oot_ref = m["bootstrap_auc"].get(oot_model, b)["auc"]
    st.markdown(
        f'<p class="stats">Trained on stays through 2009 and scored on 2010 patients, the model ranks '
        f'less well (AUC {bu["auc"]:.3f}, against {oot_ref:.3f} for the same {oot_model} model on the pooled test set) '
        f'and its probabilities '
        f'drift further: it expected {bu["mean_pred"]:.1%} '
        f'readmissions and saw {bu["base_rate"]:.1%} (observed/expected {bu["o_to_e"]:.2f}). '
        f'Re-estimating only the intercept on 2010 validation patients brings observed/expected '
        f'to {au["o_to_e"]:.2f}, without retraining.</p>', unsafe_allow_html=True)
    f = go.Figure(go.Bar(x=["Before update", "After intercept update"], y=[bu["o_to_e"], au["o_to_e"]],
                         marker_color=[MUTED, STEEL], width=0.45,
                         text=[f'{bu["o_to_e"]:.2f}', f'{au["o_to_e"]:.2f}'], textposition="outside"))
    f.add_hline(y=1, line=dict(color=INK, width=1, dash="dot"))
    layout(f, height=260, title="Observed / expected readmissions, 2010",
           yaxis=dict(range=[0, max(1.3, bu["o_to_e"] * 1.25, au["o_to_e"] * 1.25)]))
    st.plotly_chart(f, width="stretch")

# -------- subgroups
sub = pd.DataFrame(m["subgroups"])
if not sub.empty:
    st.header("Does it hold up across groups?")
    sub = sub.copy()
    sub["level"] = np.where(sub["group"] == "dis_year", "discharged " + sub["level"], sub["level"])
    sub["label"] = sub["level"] + "  (n=" + sub["n"].map("{:,}".format) + ")"
    f = go.Figure(go.Scatter(x=sub["o_to_e"], y=sub["label"], mode="markers",
                             marker=dict(size=11, color=STEEL),
                             customdata=sub[["auc", "base_rate"]],
                             hovertemplate="O/E %{x:.2f}<br>AUC %{customdata[0]:.3f}"
                                           "<br>base rate %{customdata[1]:.1%}<extra></extra>"))
    f.add_vline(x=1, line=dict(color=INK, width=1, dash="dot"))
    layout(f, height=60 + 38 * len(sub), title="Observed / expected by age band, sex and discharge year",
           xaxis=dict(range=[0.5, 1.5], title="Observed / expected (1 = calibrated)"),
           yaxis=dict(autorange="reversed"))
    st.plotly_chart(f, width="stretch")
    st.markdown('<p class="note">Hover a point for its AUC. The model is calibrated within age and sex, '
                'but not within a single discharge year, because SynPUF readmission rates fall from 2008 to 2010 '
                'and the model is not told the year.</p>',
                unsafe_allow_html=True)

# -------- drivers
st.header("What the model leans on")
top = imp.head(10).iloc[::-1]
f = go.Figure(go.Bar(x=top["importance"], y=top["feature"], orientation="h", marker_color=STEEL,
                     error_x=dict(type="data", array=top["std"], color=MUTED, thickness=1)))
imp_method = m.get("importance_method", "permutation importance on the validation split")
layout(f, height=360, title="Relative importance in the chosen model",
       xaxis=dict(title="Importance"))
st.plotly_chart(f, width="stretch")
st.markdown(f'<p class="note">Method: {imp_method}. Importance is predictive, not causal: '
            'a feature can matter here because it proxies for frailty.</p>', unsafe_allow_html=True)

# -------- real CMS payment data
def read_table(name: str) -> pd.DataFrame | None:
    for ext, reader in ((".parquet", pd.read_parquet), (".csv", pd.read_csv)):
        if (DATA / f"{name}{ext}").exists():
            return reader(DATA / f"{name}{ext}")
    return None


drg_all, hs_all = read_table("drg_price_variation"), read_table("hospital_index_summary")
if drg_all is not None and hs_all is not None:
    st.header("Same diagnosis, different price")
    drg = drg_all.sort_values("spread_rank").head(15).iloc[::-1]
    drg["short"] = drg["drg_definition"].str.slice(0, 48)
    f = go.Figure()
    for _, r in drg.iterrows():
        f.add_trace(go.Scatter(x=[r["p10_payment"], r["p90_payment"]], y=[r["short"]] * 2, mode="lines",
                               line=dict(color=RULE, width=6), hoverinfo="skip"))
    f.add_trace(go.Scatter(x=drg["p10_payment"], y=drg["short"], mode="markers",
                           marker=dict(color=MUTED, size=9), name="10th percentile hospital",
                           hovertemplate="P10 $%{x:,.0f}<extra></extra>"))
    f.add_trace(go.Scatter(x=drg["p90_payment"], y=drg["short"], mode="markers",
                           marker=dict(color=STEEL, size=9), name="90th percentile hospital",
                           hovertemplate="P90 $%{x:,.0f}<extra></extra>"))
    layout(f, height=520, title="Medicare total payment per discharge, FY2015: 10th to 90th percentile hospital",
           xaxis=dict(title="Average total payment (log scale)", type="log", tickprefix="$"))
    st.plotly_chart(f, width="stretch")
    st.markdown('<p class="note">The 15 diagnosis groups with the widest spread among those billed by at least '
                '100 hospitals.</p>', unsafe_allow_html=True)

    hs = hs_all
    hs = hs[hs["hospitals"] >= 20].iloc[::-1]
    f = go.Figure()
    for _, r in hs.iterrows():
        f.add_trace(go.Box(y=[f'{r["category"]} ({r["hospitals"]:,})'], q1=[r["q1"]], median=[r["median"]],
                           q3=[r["q3"]], lowerfence=[r["p05"]], upperfence=[r["p95"]], orientation="h",
                           marker_color=STEEL, line=dict(width=1.2), fillcolor="#DCE7EC"))
    f.add_vline(x=1, line=dict(color=INK, width=1, dash="dot"))
    layout(f, height=300, title="Case-mix-adjusted payment index by CMS readmission measures",
           xaxis=dict(title="Actual / expected payments (whiskers: 5th to 95th percentile)"))
    st.plotly_chart(f, width="stretch")
    worse = hs.set_index("category")["pooled_index"]
    st.markdown(
        f'<p class="note">Real CMS FY2015 data. Pooled across hospitals, those worse than national on more '
        f'readmission measures are paid {worse.get("Worse on more measures", float("nan")) - 1:+.1%} relative to '
        f'their case mix, against {worse.get("Better on more measures", float("nan")) - 1:+.1%} for those better '
        f'on more. This is a correlation: area wage adjustments and teaching status raise payments and may also '
        f'track readmission performance.</p>', unsafe_allow_html=True)
