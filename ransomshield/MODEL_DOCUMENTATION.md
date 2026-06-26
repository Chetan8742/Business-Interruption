# Model Documentation — RansomShield Ransomware BI Pricing Engine

## 1. Scope

Use Case 2 from the onboarding brief: price ransomware business-interruption (BI) risk
for financial-institution policies via Monte Carlo simulation, replacing the starter
script's placeholder distributions and crude formulas with values fit/calibrated against
the real mock datasets.

## 2. Components

### Component F — Per-system downtime distributions

A 2-component Gaussian mixture is fit on `log(total_downtime_hours)` for each of the 6
outage categories in `06_outage_events.csv` (`sklearn.mixture.GaussianMixture`), capturing
the "clean recovery vs. rebuild" bimodality the brief calls for:

| Category | n | Clean-recovery mode | Rebuild mode |
|---|---|---|---|
| Trading Platform | 41 | ~27h (w=0.30) | ~152h (w=0.70) |
| Core Banking | 39 | ~54h (w=0.46) | ~268h (w=0.54) |
| Customer Portal | 47 | ~42h (w=0.57) | ~186h (w=0.43) |
| Payment Processing | 40 | ~15h (w=0.24) | ~137h (w=0.76) |
| Email/Productivity | 36 | ~63h (w=0.66) | ~358h (w=0.34) |
| Multiple Systems | 37 | ~41h (w=0.38) | ~279h (w=0.62) |

Guardrail: if a category had fewer than 25 observations, or the fit produced a degenerate
component (weight < 4% or σ < 0.05), the code falls back to a single lognormal. All 6
categories here had enough data for a stable mixture.

**Taxonomy mismatch.** `05_system_recovery_profiles.csv` uses 8 system classes;
`06_outage_events.csv` uses 6 coarser categories. These were mapped explicitly
(`src/data_loader.OUTAGE_TO_RECOVERY_MAP`) rather than silently coerced — 3 recovery
classes (Back-Office/ERP, Market Data Infrastructure, Settlement & Clearing) never appear
as a *named* outage category and only enter the model through "Multiple Systems" events.

### Component G — Time-of-occurrence revenue multiplier

A 365-day calendar lookup (`src/calendar_multiplier.py`) extends the starter script's flat
table:

- Base: regular=1.00, month-end window=1.40, quarter-end window=1.85, weekend=0.55
- **New:** FOMC meeting days (confirmed 2026 Fed schedule) carry a 2.0× multiplier for
  trading-sensitive sub-sectors (Hedge Fund, Broker-Dealer, Investment Bank, Custodian Bank)
- **New:** tax season (Jan 15–Apr 15) carries a 1.5× multiplier for lending/payments
  fintechs

All multipliers are vectorized lookups (no per-event `datetime` math in the simulation loop)
and exposed as dashboard sliders.

### Component H — Regulatory cost overlay

Extends the starter's single 36-hour rule into a **regulator-class-aware ladder**
(`src/regulatory_overlay.py`), since OCC/FDIC/FRB, NCUA, SEC/FINRA, and state regulators
operate under different notification regimes:

- **Federal banking (OCC/FDIC/FRB):** 4h (service-provider customer notice) → 24h (CIRCIA
  ransom-payment reporting) → 36h (joint Computer-Security Incident Notification Rule) →
  72h (CIRCIA covered-incident reporting) → 1wk / 2wk (heightened supervision, consent-order risk)
- **Credit unions (NCUA):** 24h / 72h (NCUA incident-notification rule) / 1wk / 2wk
- **Securities (SEC/FINRA):** 24h / 96h (~4 business days, Item 1.05 Form 8-K materiality
  trigger) / 1wk / 2wk
- **Consumer finance / state:** slower-moving state breach-notification statutes, 72h / 1wk / 2wk

All dollar magnitudes are **illustrative thresholds**, not fit from data — the mock claims
file has no regulatory-fine field to calibrate against. They're dashboard-adjustable via a
single severity-scale slider.

### Frequency proxy (stand-in for Component B / UC1)

The brief asks for "Poisson with frequency from Component B" — the UC1 frequency model,
a separate workstream not built here. Rather than reuse the starter's ungrounded
`0.10 * (5 - maturity) / 2.5` formula, `src/frequency.py` calibrates directly from real data:

1. Base rate per sub-sector = (ransomware claims in `02_claims.csv`) / (policy-year exposure)
2. **Limited-fluctuation credibility** weighting toward the portfolio-wide rate (full
   credibility at 20 policy-years) — avoids zero-frequency artifacts in thin sub-sectors
   like Custodian Bank (0 ransomware claims on file)
3. Individual-policy adjustment via NIST control maturity and prior-incident history,
   centered to average 1.0× within each sub-sector

Base frequencies range from 1.7% (Custodian Bank, credibility-shrunk) to 6.9%
(Fintech-Lending) annually.

### Cost-component ratios

`extra_expense`, `forensics`, and `restoration` are modeled as multiplicative ratios of
lost revenue (lognormal noise), fit directly from `06_outage_events.csv` rather than the
starter's hardcoded guesses:

| Component | Calibrated mean ratio | Starter script's guess |
|---|---|---|
| Extra expense | 0.414 × lost revenue | flat 0.35× |
| Forensics | 0.185 × lost revenue (corr. 0.96 with lost revenue) | min($2.5M, 0.12×) |
| Restoration | 0.234 × lost revenue (corr. 0.84) | flat $4,000/hour |

### Component I — Monte Carlo engine

Fully vectorized per policy: for `n_sims × max_events` (capped at 10/year) array
operations — no Python loop over simulations or events. A Python loop remains only over
*policies* at the portfolio level, since each policy has distinct exposure/frequency/
regulator inputs.

Per simulated event: sample category → sample downtime (Component F) → apply hot-DR-site
mitigation and RTO-improvement factor → sample day-of-year → time multiplier (Component G)
→ compute lost revenue → cost-ratio components → regulatory overlay (Component H) →
probabilistic ransomware/ransom-payment layer.

**"Multiple Systems" correlation.** ~15% of historical events hit multiple systems with one
shared outage duration (not independent per-system outages). Modeled by summing the
policy's top-3 most revenue-dependent systems' `revenue_dependency_pct` rather than treating
multi-system events as several independent single-system draws — addressing the starter
script's explicit "add multi-system correlation" next step.

## 3. Critical calibration finding: the non-recoverable revenue fraction

The starter script (and the most natural first implementation) computes lost revenue as:

```
lost_revenue = (downtime_hours / 24) × daily_revenue × revenue_dependency_pct × time_multiplier
```

Back-testing this formula against all 240 historical outage events (using each event's
actual downtime, the policy's actual revenue, and the actual `is_quarter_end` /
`is_month_end` / `is_weekend_outage` flags to compute the exact same time multiplier)
against the *actual* `lost_revenue_usd` on file showed:

- Median ratio (actual ÷ formula-predicted): **0.0256**
- Sum-weighted ratio across all 240 events: **0.0239**

In other words, the naive formula overstates loss by **~40×**. Tracing this to
`generate_mock_data.py` confirmed why: the mock generator derives `bi_loss_usd` from an
independent severity model and only *afterward* splits it into `lost_revenue` (45-65%),
`extra_expense`, `forensics` (5-15%), and `restoration` (the remainder) —
`revenue_dependency_pct` in `05_system_recovery_profiles.csv` was never mechanically used to
generate `lost_revenue_usd` in the first place.

This isn't just a data artifact to paper over — it matches real BI-insurance theory: a
"loss of income" claim is net of saved costs and post-event catch-up capacity. Most
transactional revenue during an IT outage is *deferred* (a payment that doesn't process
today processes tomorrow), not permanently lost. Only a small, genuinely non-recoverable
fraction should count.

**Fix:** `SimParams.non_recoverable_fraction` (default 0.025, dashboard-adjustable) scales
gross "at-risk" revenue down to the truly-lost share, calibrated to the back-test above. This
single correction took the portfolio validation ratio from ~76× to ~1×.

## 4. Validation against historical claims

Comparing the simulated portfolio to realized experience, on an equal annual-exposure basis
(the 1,500 policy_id rows span 5 calendar years, 2020–2024, so both sides are placed on a
"one calendar year of the book" basis):

| | Annual BI loss |
|---|---|
| Historical (claims, annualized) | $32.3M |
| Simulated (Monte Carlo, post-calibration) | $32.0M |
| **Ratio** | **0.99×** |

This is the headline validation result. It's a back-test against a 240-event sample, so
treat it as "right order of magnitude and well-centered," not "precisely calibrated to the
3rd decimal" — see limitations below.

For reference, before the non-recoverable-fraction correction the same comparison was
76× too high.

## 5. Known limitations

1. **Frequency is a documented proxy, not the real UC1 model.** Should be swapped out once
   that workstream ships — `src/frequency.py` is written as a drop-in-replaceable module.
2. **Severity ratios pool all BI-causing perils**, not ransomware-only. The ransomware-only
   subsample (75 of 240 events) is too thin to fit separate downtime/cost-ratio distributions
   by peril; frequency is ransomware-specific, severity is peril-pooled.
3. **Regulatory cost-ladder dollar amounts are illustrative**, not fit from settlement data
   (no regulatory-fine field exists in the mock claims data).
4. **42% of policies (630/1,500) carry an implausible regulator/sub-sector pairing**
   (e.g., a bank with FINRA as primary regulator) — flagged via `regulator_mismatch_flag`,
   not auto-corrected. This is the intentional data-hygiene exercise called out in
   `DATA_DICTIONARY.md`; a production pipeline needs a human-reviewed exception queue here,
   not a silent fix.
5. **"Multiple Systems" correlation is simplified** to one shared outage duration across the
   top-3 dependent systems — real cascade dynamics (which systems fail first, how recovery
   sequencing affects total duration) are richer than this.
6. **The non-recoverable-fraction back-test has high per-event variance** (std of the implied
   ratio is large relative to the mean) — the median/sum-weighted estimates agree well
   (0.0256 vs 0.0239), which is reassuring, but the underlying 240-event sample is still small
   for a parameter this consequential.
7. **No reinsurance layer/tower pricing UI beyond a single ad-hoc attachment/limit
   calculator** in the dashboard — `pricing.layer_premium()` supports it; a full tower view
   (multiple layers stacked) would be the natural next addition.

## 6. Performance

The Monte Carlo engine is vectorized per policy (no Python loop over simulations/events).
On this machine: a single-policy 20,000-simulation deep dive runs in ~0.4s; the full
1,500-policy portfolio screening pass at 1,000 sims/policy runs in ~7s (cached by Streamlit
after the first load).
