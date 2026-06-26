# RansomShield — Ransomware BI Pricing Engine

**Use Case 2** from the intern onboarding package: a Monte Carlo business-interruption
pricing model for ransomware risk at financial institutions, with a Streamlit dashboard
on top (Components F–J).

Built on the real mock datasets provided (`01_policies.csv`, `02_claims.csv`,
`05_system_recovery_profiles.csv`, `06_outage_events.csv`) — not synthetic stand-ins —
and validated against them (see `MODEL_DOCUMENTATION.md`).

## What's here

```
ransomshield/
├── app.py                      # Streamlit dashboard (Component J) — run this
├── fit_pipeline.py             # Reproducible batch script: fit, validate, price the full book
├── src/
│   ├── data_loader.py          # Loads CSVs, maps the two system-naming taxonomies, flags data-quality issues
│   ├── downtime_models.py      # Component F — bimodal (clean-recovery vs rebuild) downtime mixtures
│   ├── calendar_multiplier.py  # Component G — calendar-aware time-of-occurrence revenue multiplier
│   ├── regulatory_overlay.py   # Component H — stepwise regulatory cost ladder by regulator class
│   ├── frequency.py            # Frequency proxy (stand-in for the not-yet-built UC1 model), credibility-weighted
│   ├── cost_ratios.py          # Extra expense / forensics / restoration ratios, calibrated from real data
│   ├── monte_carlo.py          # Component I — vectorized Monte Carlo engine
│   ├── pricing.py              # VaR/TVaR, technical premium, layer/tower pricing
│   └── portfolio.py            # Orchestration: ties every component together
├── data/                       # Copies of the provided mock CSVs (+ pipeline output)
├── requirements.txt
└── MODEL_DOCUMENTATION.md      # Full methodology, calibration findings, validation, limitations
```

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app has three views (sidebar):
- **Portfolio Overview** — book-wide screening pass, sub-sector and vendor-concentration
  charts, sortable/filterable account table, CSV export.
- **Account Deep-Dive** — pick any policy, run a high-resolution (20,000-sim) simulation,
  loss-distribution histogram with VaR/TVaR markers, premium waterfall, layer/tower pricing
  calculator, and what-if sensitivity sliders (ransomware frequency, control maturity, RTO,
  regulator).
- **Methodology & Validation** — downtime mixture fits vs. the historical histogram per
  system class, frequency calibration table, and the portfolio-level back-test against real
  claims experience.

Also runnable as a standalone reproducible script:

```bash
python fit_pipeline.py
```

This re-fits every component, prints diagnostics, validates against history, and writes
`data/bi_pricing_output_full.csv` (one priced row per policy).

## Deploying to Streamlit Community Cloud

1. Push this folder to a GitHub repo (public or private).
2. Go to share.streamlit.io, sign in with GitHub, click **New app**, point it at the repo
   and `app.py`.
3. Streamlit Cloud installs `requirements.txt` automatically — no extra config needed.
4. First load will take ~15-20s while it fits the downtime mixtures and runs the initial
   portfolio screening pass; after that, `st.cache_resource`/`st.cache_data` keep it fast.

I can't push to GitHub or hit Streamlit Cloud's API directly from here, so the actual
"click Deploy" step needs to happen from your account — everything else is ready to go.

## Key design decisions worth knowing about

- **Frequency is a documented proxy**, not the real UC1 gradient-boosted model (that's a
  separate workstream). It's calibrated from real ransomware claims via limited-fluctuation
  credibility, not an arbitrary formula — see `src/frequency.py`.
- **The "non-recoverable revenue fraction" (~2.5%) was back-calibrated against the real
  outage data**, not assumed. Naively multiplying downtime × revenue × `revenue_dependency_pct`
  overstated loss ~40x — see `MODEL_DOCUMENTATION.md` for the full back-test.
- **"Multiple Systems" events are modeled with correlation**: one shared outage duration hits
  the policy's top-3 most revenue-dependent systems simultaneously, addressing the starter
  script's "add multi-system correlation" next step.
- **Regulatory cost overlay is regulator-class-aware**, not a single flat 36-hour rule: federal
  banking (OCC/FDIC/FRB), credit unions (NCUA), securities (SEC/FINRA), and
  consumer-finance/state regulators each get their own notification-timeline cost ladder.
