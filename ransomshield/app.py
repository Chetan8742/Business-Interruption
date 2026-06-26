"""
RansomShield — Ransomware BI Pricing Dashboard (Component J)

Run locally with:  streamlit run app.py
"""
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

from src.portfolio import Engine
from src.monte_carlo import SimParams
from src.pricing import loss_metrics, technical_premium, layer_premium
from src.downtime_models import category_pdf
from src.data_loader import ALL_EVENT_CATEGORIES

st.set_page_config(page_title="RansomShield BI Pricing", page_icon="🛡️", layout="wide")

PRIMARY = "#5B8DEF"
DANGER = "#E0556B"
OK = "#34C28E"
MUTED = "#8993A4"

st.markdown("""
<style>
.metric-card {background: rgba(91,141,239,0.08); border-radius: 10px; padding: 14px 18px; border: 1px solid rgba(91,141,239,0.25);}
div[data-testid="stMetricValue"] { font-size: 1.55rem; }
.small-note {color: #8993A4; font-size: 0.85rem;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading mock book & fitting Components F/B (downtime mixtures, frequency)...")
def get_engine():
    return Engine()


@st.cache_data(show_spinner="Running portfolio-wide Monte Carlo screening pass...")
def get_portfolio_table(n_sims: int, seed: int):
    eng = get_engine()
    params = SimParams(n_sims=n_sims, seed=seed)
    return eng.simulate_portfolio(params)


@st.cache_data(show_spinner=False)
def get_deep_dive(policy_id, n_sims, seed, ransomware_mult, maturity_override, regulator_override,
                   rto_factor, dr_strength, nrf, reg_scale, risk_load, expense_ratio):
    eng = get_engine()
    params = SimParams(
        n_sims=n_sims, seed=seed, risk_load=risk_load, expense_ratio=expense_ratio,
        dr_mitigation_strength=dr_strength, rto_improvement_factor=rto_factor,
        ransomware_freq_multiplier=ransomware_mult, regulatory_severity_scale=reg_scale,
        non_recoverable_fraction=nrf,
    )
    return eng.simulate_one(policy_id, params, maturity_override=maturity_override,
                             regulator_override=regulator_override)


def fmt_money(x, decimals=0):
    if abs(x) >= 1e9:
        return f"${x/1e9:,.2f}B"
    if abs(x) >= 1e6:
        return f"${x/1e6:,.2f}M"
    if abs(x) >= 1e3:
        return f"${x/1e3:,.1f}K"
    return f"${x:,.{decimals}f}"


eng = get_engine()
policies = eng.policies

st.sidebar.title("🛡️ RansomShield")
st.sidebar.caption("Ransomware Business-Interruption Pricing Engine — Use Case 2")
mode = st.sidebar.radio("View", ["Portfolio Overview", "Account Deep-Dive", "Methodology & Validation"])
st.sidebar.markdown("---")
st.sidebar.markdown(
    "<span class='small-note'>Built on synthetic mock data (DATA_DICTIONARY.md). "
    "Not real portfolio insight — development & demo use only.</span>",
    unsafe_allow_html=True,
)

# ======================================================================================
# PORTFOLIO OVERVIEW
# ======================================================================================
if mode == "Portfolio Overview":
    st.title("Portfolio Overview")
    st.caption("Screening-pass Monte Carlo across the full 1,500-policy book. "
               "Select an account in **Account Deep-Dive** for a high-resolution simulation.")

    c1, c2 = st.columns([3, 1])
    with c2:
        n_sims_portfolio = st.select_slider("Screening sims/policy", [500, 1000, 1500, 3000], value=1000)

    df = get_portfolio_table(n_sims_portfolio, 42)

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Policies priced", f"{len(df):,}")
    k2.metric("Total expected BI loss / yr", fmt_money(df.expected_bi_loss.sum()))
    k3.metric("Total BI technical premium", fmt_money(df.bi_technical_premium.sum()))
    k4.metric("Aggregate VaR 99 (sum)", fmt_money(df.var_99.sum()))
    n_mismatch = int(policies["regulator_mismatch_flag"].sum())
    k5.metric("Regulator/sub-sector flags", f"{n_mismatch}", help="Policies where the primary_regulator looks implausible for that sub_sector — data-hygiene exception queue.")

    st.markdown("#### Expected BI loss & technical premium by sub-sector")
    by_sector = df.groupby("sub_sector").agg(
        expected_bi_loss=("expected_bi_loss", "sum"), bi_technical_premium=("bi_technical_premium", "sum"),
        n_policies=("policy_id", "count"),
    ).sort_values("expected_bi_loss", ascending=False).reset_index()
    fig = go.Figure()
    fig.add_bar(name="Expected BI Loss", x=by_sector.sub_sector, y=by_sector.expected_bi_loss, marker_color=PRIMARY)
    fig.add_bar(name="BI Technical Premium", x=by_sector.sub_sector, y=by_sector.bi_technical_premium, marker_color=DANGER)
    fig.update_layout(barmode="group", height=420, legend=dict(orientation="h", y=1.1),
                       margin=dict(t=10, b=10), yaxis_title="USD / year")
    st.plotly_chart(fig, width='stretch')

    st.markdown("#### Concentration / accumulation risk by core banking vendor")
    st.caption("If a single core-banking vendor goes down, every policy on that vendor is exposed simultaneously — "
               "this view sums tail risk (VaR 99) by vendor rather than averaging it away.")
    by_vendor = df.groupby("core_banking_vendor").agg(var_99_sum=("var_99", "sum"), n_policies=("policy_id", "count")) \
        .sort_values("var_99_sum", ascending=False).reset_index()
    fig2 = px.bar(by_vendor, x="core_banking_vendor", y="var_99_sum", color="var_99_sum",
                  color_continuous_scale="Reds", labels={"var_99_sum": "Summed VaR 99 (USD)", "core_banking_vendor": "Vendor"})
    fig2.update_layout(height=380, margin=dict(t=10, b=10), coloraxis_showscale=False)
    st.plotly_chart(fig2, width='stretch')

    st.markdown("#### Account-level pricing table")
    f1, f2, f3 = st.columns(3)
    sector_filter = f1.multiselect("Sub-sector", sorted(df.sub_sector.unique()))
    reg_filter = f2.multiselect("Primary regulator", sorted(df.primary_regulator.unique()))
    sort_by = f3.selectbox("Sort by", ["var_99", "expected_bi_loss", "bi_technical_premium", "revenue_mm"], index=0)

    show = df.copy()
    if sector_filter:
        show = show[show.sub_sector.isin(sector_filter)]
    if reg_filter:
        show = show[show.primary_regulator.isin(reg_filter)]
    show = show.sort_values(sort_by, ascending=False)

    display_cols = ["policy_id", "insured_id", "sub_sector", "primary_regulator", "revenue_mm",
                     "control_maturity_nist", "expected_bi_loss", "var_95", "var_99", "bi_technical_premium",
                     "charged_premium_total"]
    st.dataframe(
        show[display_cols].head(200).style.format({
            "revenue_mm": "{:,.0f}", "control_maturity_nist": "{:.1f}",
            "expected_bi_loss": "${:,.0f}", "var_95": "${:,.0f}", "var_99": "${:,.0f}",
            "bi_technical_premium": "${:,.0f}", "charged_premium_total": "${:,.0f}",
        }),
        width='stretch', height=420,
    )
    st.download_button("⬇️ Download full priced book (CSV)", df.to_csv(index=False).encode(),
                        "bi_pricing_output_full.csv", "text/csv")

# ======================================================================================
# ACCOUNT DEEP-DIVE
# ======================================================================================
elif mode == "Account Deep-Dive":
    st.title("Account Deep-Dive")

    c1, c2 = st.columns(2)
    sector_pick = c1.selectbox("Filter by sub-sector (optional)", ["All"] + sorted(policies.sub_sector.unique()))
    pool = policies if sector_pick == "All" else policies[policies.sub_sector == sector_pick]
    policy_id = c2.selectbox("Account (policy_id)", sorted(pool.policy_id.unique()))

    row = policies.loc[policies.policy_id == policy_id].iloc[0]

    st.markdown("#### Account profile")
    p1, p2, p3, p4, p5 = st.columns(5)
    p1.metric("Sub-sector", row.sub_sector)
    p2.metric("Revenue", f"${row.revenue_mm:,.0f}M")
    p3.metric("Primary regulator", row.primary_regulator + (" ⚠️" if row.regulator_mismatch_flag else ""))
    p4.metric("NIST control maturity", f"{row.control_maturity_nist:.1f} / 5")
    p5.metric("Prior incidents (3yr)", int(row.prior_incidents_3yr))
    if row.regulator_mismatch_flag:
        st.warning(f"⚠️ Data-hygiene flag: `{row.primary_regulator}` is an unusual primary regulator for a "
                   f"`{row.sub_sector}` — confirm before using this account in production pricing.")

    st.markdown("---")
    st.markdown("#### Sensitivity sliders")
    s1, s2, s3, s4 = st.columns(4)
    ransomware_mult = s1.slider("Ransomware frequency ×", 0.25, 3.0, 1.0, 0.05,
                                 help="Stress-test a higher/lower ransomware threat environment than the calibrated baseline.")
    maturity_override = s2.slider("Control maturity (NIST)", 1.0, 5.0, float(row.control_maturity_nist), 0.1,
                                   help="What-if: how would improving/degrading this account's control maturity move its frequency & premium?")
    regulator_override = s3.selectbox("Regulator (what-if)", sorted(policies.primary_regulator.unique()),
                                       index=sorted(policies.primary_regulator.unique()).index(row.primary_regulator))
    rto_factor = s4.slider("RTO / recovery-ops factor", 0.5, 1.5, 1.0, 0.05,
                            help="<1.0 = faster recovery than the historical baseline (e.g. DR investment); >1.0 = slower.")

    with st.expander("Advanced parameters"):
        a1, a2, a3, a4 = st.columns(4)
        dr_strength = a1.slider("Hot-DR mitigation strength", 0.0, 0.6, 0.30, 0.05)
        nrf = a2.slider("Non-recoverable revenue fraction", 0.005, 0.10, 0.025, 0.005,
                         help="Calibrated to ~0.025 against historical outage events — see Methodology tab.")
        reg_scale = a3.slider("Regulatory cost severity ×", 0.25, 2.0, 1.0, 0.05)
        risk_load = a4.slider("Risk load", 0.05, 0.75, 0.30, 0.05)
        expense_ratio = st.slider("Expense ratio", 0.05, 0.45, 0.25, 0.05)

    n_sims_deep = 20_000
    sim = get_deep_dive(policy_id, n_sims_deep, 7, ransomware_mult, maturity_override, regulator_override,
                         rto_factor, dr_strength, nrf, reg_scale, risk_load, expense_ratio)
    losses = sim["losses"]
    metrics = loss_metrics(losses)
    premium = technical_premium(metrics["mean"], risk_load, expense_ratio)

    st.markdown("---")
    st.markdown("#### Loss distribution & premium")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Annual frequency (λ)", f"{sim['lambda']:.3f}")
    m2.metric("Expected annual BI loss", fmt_money(metrics["mean"]))
    m3.metric("VaR 95 / 99", f"{fmt_money(metrics['var_95'])} / {fmt_money(metrics['var_99'])}")
    m4.metric("TVaR 95 / 99", f"{fmt_money(metrics['tvar_95'])} / {fmt_money(metrics['tvar_99'])}")
    m5.metric("BI technical premium", fmt_money(premium))

    col_a, col_b = st.columns([2, 1])
    with col_a:
        nonzero = losses[losses > 1000]
        if len(nonzero) > 20:
            fig = px.histogram(nonzero, nbins=60, color_discrete_sequence=[PRIMARY])
            fig.update_layout(showlegend=False, height=380, margin=dict(t=30, b=10),
                               xaxis_title="Annual BI loss (USD, conditional on loss > $1k)", yaxis_title="Simulations")
            for val, label, color in [(metrics["var_95"], "VaR 95", "#F4B860"), (metrics["var_99"], "VaR 99", DANGER)]:
                fig.add_vline(x=val, line_dash="dash", line_color=color,
                              annotation_text=label, annotation_position="top")
            st.plotly_chart(fig, width='stretch')
        else:
            st.info("Fewer than 20 simulated years had a material loss at this frequency — "
                    "try raising the ransomware frequency slider to see the loss distribution shape.")
        st.caption(f"P(zero-loss year) = {(losses < 1000).mean():.1%} — driven by annual frequency λ={sim['lambda']:.3f}.")

    with col_b:
        bk = sim["breakdown"]
        waterfall_labels = ["Lost revenue", "Extra expense", "Forensics", "Restoration", "Regulatory", "Ransom paid", "Expected loss"]
        waterfall_vals = [bk["lost_revenue"], bk["extra_expense"], bk["forensics"], bk["restoration"], bk["regulatory"], bk["ransom"], 0]
        fig_wf = go.Figure(go.Waterfall(
            x=waterfall_labels, measure=["relative"] * 6 + ["total"], y=waterfall_vals,
            increasing=dict(marker_color=DANGER), totals=dict(marker_color=PRIMARY),
        ))
        fig_wf.update_layout(height=380, margin=dict(t=30, b=10), title="Expected-loss decomposition")
        st.plotly_chart(fig_wf, width='stretch')

    st.markdown("---")
    st.markdown("#### Layer / tower pricing")
    st.caption("Price a specific reinsurance or program layer: limit excess of attachment, applied to the simulated annual loss distribution.")
    l1, l2 = st.columns(2)
    attachment = l1.number_input("Attachment (USD)", min_value=0, value=int(metrics["var_95"]), step=100_000, format="%d")
    limit = l2.number_input("Limit (USD)", min_value=100_000, value=max(int(metrics["var_99"] - metrics["var_95"]), 1_000_000), step=100_000, format="%d")
    lp = layer_premium(losses, attachment, limit, risk_load, expense_ratio)
    l3, l4, l5 = st.columns(3)
    l3.metric("Layer technical premium", fmt_money(lp["layer_technical_premium"]))
    l4.metric("P(layer attaches)", f"{lp['probability_layer_attaches']:.2%}")
    l5.metric("P(layer exhausts)", f"{lp['probability_layer_exhausts']:.2%}")

    st.caption(f"Note: `charged_premium_total` on file for this account is ${row.premium_usd:,.0f} — that figure is "
               "the *whole-program* premium (all perils), not a BI-only premium, so it isn't directly comparable "
               "to the BI technical premium above.")

# ======================================================================================
# METHODOLOGY & VALIDATION
# ======================================================================================
else:
    st.title("Methodology & Validation")

    st.markdown("""
This engine implements Use Case 2 from the onboarding brief — a Monte Carlo ransomware
business-interruption pricing model — built from five components:

| Component | What it does |
|---|---|
| **F — Downtime distributions** | 2-component (clean-recovery vs. rebuild) lognormal mixture per system category, fit on `06_outage_events.csv` |
| **G — Time-of-occurrence multiplier** | Calendar-aware revenue multiplier (month/quarter-end, weekends, FOMC days for trading desks, tax season for lending/payments fintechs) |
| **H — Regulatory overlay** | Stepwise cost ladder by regulator class (federal banking 36hr rule, NCUA 72hr, SEC/FINRA ~96hr materiality, state breach laws) |
| **B-proxy — Frequency** | Credibility-weighted ransomware claim frequency by sub-sector, adjusted for control maturity & incident history (stand-in for the not-yet-built UC1 model) |
| **I — Monte Carlo engine** | Fully vectorized compound-event simulation combining F+G+H+ransom-payment layer |
""")

    st.markdown("### Component F — downtime distribution fits")
    cat_pick = st.selectbox("System category", ALL_EVENT_CATEGORIES)
    d = eng.dists[cat_pick]
    x = np.linspace(0.5, max(d.empirical.max() * 1.2, 50), 300)
    pdf = category_pdf(d, x)
    fig_d = go.Figure()
    fig_d.add_histogram(x=d.empirical, histnorm="probability density", name="Historical outages",
                        marker_color=MUTED, opacity=0.6, nbinsx=25)
    fig_d.add_scatter(x=x, y=pdf, name="Fitted mixture", line=dict(color=DANGER, width=3))
    fig_d.update_layout(height=380, margin=dict(t=20, b=10), xaxis_title="Downtime (hours)", yaxis_title="Density",
                        legend=dict(orientation="h", y=1.12))
    st.plotly_chart(fig_d, width='stretch')
    st.caption(f"n={d.n_obs} historical events · "
               f"{'2-component mixture fit' if d.used_mixture else 'single lognormal fallback (sample too small for a stable mixture fit)'} · "
               f"clean-recovery mode ≈ {np.exp(d.mus[0]):.0f}h (weight {d.weights[0]:.0%}) · "
               f"rebuild mode ≈ {np.exp(d.mus[1]):.0f}h (weight {d.weights[1]:.0%})")

    st.markdown("### Frequency calibration by sub-sector")
    st.dataframe(eng.freq_table.round(4), width='stretch')
    st.caption("`base_frequency` = credibility-weighted ransomware claim rate (limited-fluctuation credibility, "
               "k=20 policy-years full credibility). Individual policies are further adjusted for NIST control "
               "maturity and prior-incident history — see `src/frequency.py`.")

    st.markdown("### Portfolio-level validation against historical claims")
    n_years = policies.policy_year.nunique()
    hist_annual = eng.claims.bi_loss_usd.sum() / n_years
    sim_df = get_portfolio_table(2000, 42)
    sim_annual = sim_df.expected_bi_loss.sum() / n_years
    v1, v2, v3 = st.columns(3)
    v1.metric("Historical annual BI loss", fmt_money(hist_annual))
    v2.metric("Simulated annual BI loss", fmt_money(sim_annual))
    v3.metric("Ratio", f"{sim_annual/hist_annual:.2f}x")
    st.caption(
        "Both figures are placed on the same 'one calendar year of the book' basis "
        f"(claims total ÷ {n_years} years; simulated sum across all {len(policies):,} policy-term rows ÷ {n_years}, "
        "since those rows are spread across the same 5 calendar years rather than representing one year each)."
    )

    st.markdown("### Known limitations & data-quality notes")
    st.markdown(f"""
- **Frequency is a documented proxy, not the real UC1 model.** Calibrated from {eng.claims.cause_of_loss.eq('Ransomware').sum()}
  historical ransomware claims via credibility weighting — should be replaced once the UC1 frequency model ships.
- **Severity ratios pool all BI-causing perils**, not ransomware-only — the 75-event ransomware-only subsample is too
  thin to fit separate downtime/cost-ratio distributions reliably.
- **Non-recoverable revenue fraction (~2.5%)** was back-calibrated against history rather than derived mechanistically:
  `revenue_dependency_pct` in `05_system_recovery_profiles.csv` is *not* the basis the mock generator actually used
  for `lost_revenue_usd` in `06_outage_events.csv` — naively multiplying downtime × revenue × dependency% overstated
  loss by ~40x before this correction.
- **Regulatory cost-ladder dollar amounts are illustrative thresholds**, not fitted from settlement data (the mock
  claims sample has no regulatory-fine field to calibrate against).
- **{int(policies.regulator_mismatch_flag.sum())} policies ({policies.regulator_mismatch_flag.mean():.0%})** carry an
  implausible regulator / sub-sector pairing — flagged, not corrected; needs a human-reviewed exception queue in production.
- **"Multiple Systems" correlation** is modeled as a single shared outage duration affecting the policy's top-3
  most revenue-dependent systems simultaneously — a simplification of true multi-system cascade dynamics.
""")
