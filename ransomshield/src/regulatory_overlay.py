"""
Component H — Regulatory Cost Overlay.

Stepwise cost function triggered by outage duration thresholds, calibrated to
the *real* notification regimes that apply to financial-institution regulators
rather than a single flat 36-hour rule:

  - federal_banking (OCC / FDIC / FRB): the joint Computer-Security Incident
    Notification Rule — notify primary regulator within 36 hours of
    determining a notification incident occurred. We also layer in the
    related CIRCIA triggers (24h ransom-payment reporting to CISA, 72h
    covered-cyber-incident reporting) since ransomware BI events routinely hit
    both regimes at once.
  - credit_union (NCUA): a comparable incident-notification rule with a
    72-hour window.
  - securities (SEC / FINRA): no fixed-hour rule analogous to the banking
    regulators; instead a materiality-based disclosure trigger (~4 business
    days, modeled as 96 hours) under Item 1.05 of Form 8-K for issuers, plus
    FINRA member-firm notification expectations.
  - consumer_finance / state: no federal incident-notification rule; cost is
    driven by state breach-notification statutes, which are slower-moving and
    cheaper at the early-stage thresholds but still escalate for extended
    outages (examiner/AG attention, customer remediation).

All dollar figures are illustrative thresholds (not fitted from the 240-event
mock claims sample, which is too sparse to calibrate tail regulatory costs
reliably) and are exposed as adjustable parameters in the dashboard.
"""
from dataclasses import dataclass
import numpy as np

from .data_loader import REGULATOR_CLASS


@dataclass
class RegulatoryLadder:
    # (threshold_hours, incremental_fixed_cost, incremental_cost_per_revenue_mm)
    steps: list


DEFAULT_LADDERS = {
    "federal_banking": RegulatoryLadder(steps=[
        (4,    25_000,      0),       # bank-service-provider 4-hr customer notice trigger
        (24,   75_000,      0),       # CIRCIA 24-hr ransom-payment reporting (if ransomware)
        (36,   250_000,     0),       # OCC/FRB/FDIC 36-hr notification incident
        (72,   150_000,     0),       # CIRCIA 72-hr covered-cyber-incident report to CISA
        (168,  1_500_000,   200),     # >1 week: heightened supervision, exam follow-up
        (336,  5_000_000,   0),       # >2 weeks: consent-order / enforcement risk reserve
    ]),
    "credit_union": RegulatoryLadder(steps=[
        (24,   40_000,      0),
        (72,   200_000,     0),       # NCUA 72-hr notification rule
        (168,  900_000,     150),
        (336,  3_000_000,   0),
    ]),
    "securities": RegulatoryLadder(steps=[
        (24,   50_000,      0),
        (96,   400_000,     0),       # ~4 business days, Item 1.05 Form 8-K materiality trigger
        (168,  1_200_000,   180),
        (336,  4_000_000,   0),
    ]),
    "consumer_finance": RegulatoryLadder(steps=[
        (72,   30_000,      0),       # state breach-notification statutes, slower-moving
        (168,  600_000,     100),
        (336,  2_000_000,   0),
    ]),
    "state": RegulatoryLadder(steps=[
        (72,   30_000,      0),
        (168,  600_000,     100),
        (336,  2_000_000,   0),
    ]),
}


def regulator_to_class(regulator: np.ndarray) -> np.ndarray:
    return np.array([REGULATOR_CLASS.get(r, "state") for r in regulator])


def regulatory_cost(downtime_hours: np.ndarray, regulator_class: np.ndarray, revenue_mm: np.ndarray,
                     ladders: dict = None, severity_scale: float = 1.0) -> np.ndarray:
    """
    Fully vectorized. downtime_hours, regulator_class, revenue_mm must be
    broadcastable to the same shape.
    `severity_scale` is a single dashboard-controlled multiplier on every step
    (lets a user stress-test "what if regulators get tougher").
    """
    ladders = ladders or DEFAULT_LADDERS
    cost = np.zeros_like(downtime_hours, dtype=float)
    for cls, ladder in ladders.items():
        mask = regulator_class == cls
        if not mask.any():
            continue
        dt = downtime_hours[mask]
        rev = revenue_mm[mask] if np.ndim(revenue_mm) else revenue_mm
        step_cost = np.zeros_like(dt, dtype=float)
        for threshold, fixed, per_rev_mm in ladder.steps:
            hit = dt > threshold
            step_cost += hit * (fixed + per_rev_mm * rev)
        cost[mask] = step_cost
    return cost * severity_scale
