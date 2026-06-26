"""
Component I — Monte Carlo Simulation Engine.

Combines Components F (downtime), G (time-of-occurrence), H (regulatory
overlay), plus calibrated cost ratios and a ransomware-specific payment layer,
into a per-policy annual BI loss distribution.

Vectorized as instructed in the onboarding brief: for a single policy, every
simulation x every event-slot is computed with numpy array operations, never
a Python-level loop over simulations or events. A thin Python loop over
*policies* remains at the portfolio level (src/portfolio.py) since each
policy has distinct exposure/frequency/regulator inputs — but the O(n_sims *
max_events) inner work is array-vectorized throughout.

Calibration note — non-recoverable revenue fraction:
  Naively multiplying downtime x daily revenue x revenue_dependency_pct
  overstates loss by ~40x relative to the historical outage record. Back-
  testing against 06_outage_events.csv (predicted "gross revenue at risk"
  vs. actual lost_revenue_usd, holding downtime/revenue/time-of-occurrence
  fixed) shows the *realized* fraction of at-risk revenue that is truly lost
  -- rather than deferred and recovered once systems are restored -- is only
  ~2.4-2.6% (median per-event ratio 0.0256; aggregate sum-weighted ratio
  0.0239). This matches standard BI-insurance theory: indemnity covers lost
  *profit*, net of saved costs and post-event catch-up capacity, not gross
  revenue exposed during the outage window. `non_recoverable_fraction` in
  SimParams encodes this and is exposed as a dashboard sensitivity input.
"""
from dataclasses import dataclass
import numpy as np

from .data_loader import ALL_EVENT_CATEGORIES, MULTI_SYSTEM_LABEL
from .downtime_models import sample_downtime
from .calendar_multiplier import sample_multiplier, BASE_MULTIPLIERS, FOMC_MULTIPLIER, TAX_SEASON_MULTIPLIER
from .regulatory_overlay import regulatory_cost, DEFAULT_LADDERS
from .cost_ratios import sample_cost_components

MAX_EVENTS_PER_YEAR = 10  # Poisson tail cap; negligible truncation probability at realistic lambdas

# Empirical category frequencies (P(category) | an event occurs), fit from
# 06_outage_events.csv: roughly uniform across the 6 categories (15-20% each).
DEFAULT_CATEGORY_PROBS = {
    "Core Banking": 0.1625, "Customer Portal": 0.1958, "Email/Productivity": 0.1500,
    "Multiple Systems": 0.1542, "Payment Processing": 0.1667, "Trading Platform": 0.1708,
}

# Ransomware-specific calibration from 06_outage_events.csv (Ransomware-caused rows)
RANSOMWARE_SHARE_OF_EVENTS = 0.3125     # 75/240 historical BI events were ransomware-caused
RANSOM_PAID_GIVEN_RANSOMWARE = 0.20     # 15/75
RANSOM_LOG_MU = 13.0   # ~ log($440k) median-ish; fit to historical ransom_demand_usd
RANSOM_LOG_SIGMA = 1.25


@dataclass
class SimParams:
    n_sims: int = 10_000
    risk_load: float = 0.30
    expense_ratio: float = 0.25
    dr_mitigation_strength: float = 0.30     # downtime reduction if hot DR site present
    rto_improvement_factor: float = 1.0      # <1 = better recovery ops than historical baseline
    ransomware_freq_multiplier: float = 1.0  # Component J sensitivity slider
    regulatory_severity_scale: float = 1.0
    non_recoverable_fraction: float = 0.025  # see calibration note above sample_downtime usage
    time_mult_overrides: dict = None         # override BASE_MULTIPLIERS
    fomc_multiplier: float = FOMC_MULTIPLIER
    tax_season_multiplier: float = TAX_SEASON_MULTIPLIER
    seed: int = None


def simulate_policy(
    *, lam: float, regulator_class: str, sub_sector: str, revenue_mm: float,
    dependency_row, dists, calendar, params: SimParams,
) -> dict:
    """
    Returns dict with:
      losses: (n_sims,) annual BI loss array
      breakdown: mean $ contribution per component (for the premium waterfall)
    """
    rng = np.random.default_rng(params.seed)
    n_sims, max_ev = params.n_sims, MAX_EVENTS_PER_YEAR

    lam_eff = max(lam * params.ransomware_freq_multiplier, 1e-6)
    n_events = np.minimum(rng.poisson(lam_eff, size=n_sims), max_ev)
    active = np.arange(max_ev)[None, :] < n_events[:, None]                      # (n_sims, max_ev)

    cats = list(DEFAULT_CATEGORY_PROBS.keys())
    probs = np.array([DEFAULT_CATEGORY_PROBS[c] for c in cats])
    probs = probs / probs.sum()
    cat_idx = rng.choice(len(cats), size=(n_sims, max_ev), p=probs)
    downtime = sample_downtime(dists, None, rng, cat_codes=cat_idx, cat_list=cats)  # hours

    dep_lookup = np.array([dependency_row[c] for c in cats], dtype=float)        # %
    hot_dr_lookup = np.array([dependency_row[f"{c}__hot_dr"] for c in cats], dtype=float)
    dep_pct = dep_lookup[cat_idx]
    hot_dr_frac = hot_dr_lookup[cat_idx]

    eff_downtime = downtime * (1 - params.dr_mitigation_strength * hot_dr_frac) * params.rto_improvement_factor
    eff_downtime = np.clip(eff_downtime, 0.25, None)

    day_of_year = rng.integers(1, 366, size=(n_sims, max_ev))
    sub_sector_arr = np.full((n_sims, max_ev), sub_sector)
    cal = calendar if params.time_mult_overrides is None else calendar  # calendar already built with overrides upstream
    time_mult = sample_multiplier(day_of_year, sub_sector_arr, cal,
                                   fomc_mult=params.fomc_multiplier, tax_mult=params.tax_season_multiplier)

    daily_revenue = revenue_mm * 1_000_000 / 252
    # Gross revenue nominally "at risk" during the outage window, before recognizing
    # that most transactional revenue is deferred/recovered once systems are restored
    # (batch catch-up, re-presented payments, etc.) rather than permanently lost.
    # `non_recoverable_fraction` converts at-risk revenue into the truly-lost share —
    # back-calibrated against 06_outage_events.csv (median actual/raw-at-risk ratio
    # ~0.026, sum-weighted ~0.024; see MODEL_DOCUMENTATION.md for the back-test).
    gross_at_risk = (eff_downtime / 24.0) * daily_revenue * (dep_pct / 100.0) * time_mult
    lost_revenue = gross_at_risk * params.non_recoverable_fraction

    cost = sample_cost_components(lost_revenue, rng)
    extra_expense, forensics, restoration = cost["extra_expense"], cost["forensics"], cost["restoration"]

    reg_class_arr = np.full((n_sims, max_ev), regulator_class)
    reg_cost = regulatory_cost(eff_downtime, reg_class_arr, revenue_mm, severity_scale=params.regulatory_severity_scale)

    is_ransomware = rng.random((n_sims, max_ev)) < RANSOMWARE_SHARE_OF_EVENTS
    is_paid = is_ransomware & (rng.random((n_sims, max_ev)) < RANSOM_PAID_GIVEN_RANSOMWARE)
    ransom_amt = np.exp(rng.normal(RANSOM_LOG_MU, RANSOM_LOG_SIGMA, size=(n_sims, max_ev))) * is_paid

    event_loss = (lost_revenue + extra_expense + forensics + restoration + reg_cost + ransom_amt) * active

    losses = event_loss.sum(axis=1)
    breakdown = {
        "lost_revenue": float((lost_revenue * active).sum(axis=1).mean()),
        "extra_expense": float((extra_expense * active).sum(axis=1).mean()),
        "forensics": float((forensics * active).sum(axis=1).mean()),
        "restoration": float((restoration * active).sum(axis=1).mean()),
        "regulatory": float((reg_cost * active).sum(axis=1).mean()),
        "ransom": float((ransom_amt * active).sum(axis=1).mean()),
    }
    return {"losses": losses, "breakdown": breakdown, "n_events_mean": float(n_events.mean())}
