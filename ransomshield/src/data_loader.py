"""
Data loading and entity-mapping utilities for the RansomShield BI Pricing Engine.

Handles the (intentionally messy) join between two system-naming taxonomies:
  - 05_system_recovery_profiles.csv uses 8 granular system classes
  - 06_outage_events.csv uses 6 coarser "systems_affected" categories (+ "Multiple Systems")

This mismatch is realistic — in production, claims/ops data and risk-engineering
data are rarely tagged with the same taxonomy. We resolve it with an explicit
mapping table rather than silently coercing one onto the other.
"""
from pathlib import Path
import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# --- Outage taxonomy (6 categories) -> System-recovery taxonomy (8 classes) ---
# "Multiple Systems" is handled separately (correlated multi-system event).
OUTAGE_TO_RECOVERY_MAP = {
    "Trading Platform": "Trading/OMS",
    "Core Banking": "Core Banking Platform",
    "Customer Portal": "Customer Digital Channels",
    "Payment Processing": "Payment Processing",
    "Email/Productivity": "Email & Productivity",
}
SINGLE_SYSTEM_CATEGORIES = list(OUTAGE_TO_RECOVERY_MAP.keys())
MULTI_SYSTEM_LABEL = "Multiple Systems"
ALL_EVENT_CATEGORIES = SINGLE_SYSTEM_CATEGORIES + [MULTI_SYSTEM_LABEL]

# System-recovery classes that never show up as a *named primary* outage category
# in the historical claims data (Back-Office/ERP, Market Data Infrastructure,
# Settlement & Clearing). They still matter for "Multiple Systems" events.
RECOVERY_ONLY_CLASSES = [
    "Back-Office/ERP", "Market Data Infrastructure", "Settlement & Clearing",
]

REGULATOR_CLASS = {
    "OCC": "federal_banking", "FDIC": "federal_banking", "FRB": "federal_banking",
    "NCUA": "credit_union",
    "SEC": "securities", "FINRA": "securities",
    "CFPB": "consumer_finance", "State": "state",
}


def load_raw():
    policies = pd.read_csv(DATA_DIR / "01_policies.csv", parse_dates=["inception_date", "expiration_date"])
    claims = pd.read_csv(DATA_DIR / "02_claims.csv", parse_dates=["loss_date"])
    sysrec = pd.read_csv(DATA_DIR / "05_system_recovery_profiles.csv", parse_dates=["last_dr_test_date"])
    outages = pd.read_csv(DATA_DIR / "06_outage_events.csv", parse_dates=["outage_start_date"])
    return policies, claims, sysrec, outages


def flag_regulator_subsector_mismatches(policies: pd.DataFrame) -> pd.DataFrame:
    """
    Component-1.3 data-hygiene task: identify the intentional regulator/sub-sector
    mismatches called out in the onboarding doc (e.g. a bank with FINRA as
    primary regulator). We flag rather than silently drop, since a real
    underwriting pipeline needs a human-reviewable exception queue.
    """
    plausible = {
        "Regional Bank": {"OCC", "FDIC", "FRB", "State"},
        "Community Bank": {"OCC", "FDIC", "FRB", "State"},
        "National Bank": {"OCC", "FDIC", "FRB"},
        "Credit Union": {"NCUA"},
        "Broker-Dealer": {"SEC", "FINRA"},
        "Investment Bank": {"SEC", "FINRA"},
        "Custodian Bank": {"OCC", "FDIC", "FRB"},
        "Asset Manager": {"SEC", "State"},
        "Hedge Fund": {"SEC", "State"},
        "Insurance Carrier": {"State"},
        "Fintech-Payments": {"CFPB", "State"},
        "Fintech-Lending": {"CFPB", "State"},
    }
    out = policies.copy()
    out["regulator_mismatch_flag"] = out.apply(
        lambda r: r["primary_regulator"] not in plausible.get(r["sub_sector"], {r["primary_regulator"]}),
        axis=1,
    )
    return out


def build_policy_system_dependency(policies: pd.DataFrame, sysrec: pd.DataFrame) -> pd.DataFrame:
    """
    For every policy_id, produce a wide table of revenue_dependency_pct for each
    of the 5 mapped single-system categories, plus a `Multiple Systems` figure
    (sum of the policy's top-K most revenue-dependent systems, where K is the
    empirical average n_systems_affected of historical "Multiple Systems"
    events). Missing policy/system combos fall back to the portfolio-wide mean
    for that system class (documented limitation — see MODEL_DOCUMENTATION.md).

    Fully vectorized (pivot + reindex), no per-policy Python loop — at 1,500+
    policies this matters for app responsiveness.
    """
    portfolio_mean_dep = sysrec.groupby("system_class")["revenue_dependency_pct"].mean()
    dr_site_rate = sysrec.groupby("system_class")["has_hot_dr_site"].mean()

    dep_pivot = sysrec.pivot_table(index="policy_id", columns="system_class",
                                    values="revenue_dependency_pct", aggfunc="mean")
    dr_pivot = sysrec.pivot_table(index="policy_id", columns="system_class",
                                   values="has_hot_dr_site", aggfunc="mean")

    all_ids = policies["policy_id"]
    dep_pivot = dep_pivot.reindex(all_ids)
    dr_pivot = dr_pivot.reindex(all_ids)

    out = pd.DataFrame(index=all_ids)
    for cat, rec_class in OUTAGE_TO_RECOVERY_MAP.items():
        col = dep_pivot[rec_class] if rec_class in dep_pivot.columns else pd.Series(np.nan, index=all_ids)
        out[cat] = col.fillna(portfolio_mean_dep.get(rec_class, 10.0)).values
        dr_col = dr_pivot[rec_class] if rec_class in dr_pivot.columns else pd.Series(np.nan, index=all_ids)
        out[f"{cat}__hot_dr"] = dr_col.fillna(dr_site_rate.get(rec_class, 0.4)).values

    # Multi-system dependency: sum of each policy's top-K dependent systems
    # across all 8 recovery classes it has on file.
    K = 3  # ~ empirical mean n_systems_affected for "Multiple Systems" events
    dep_filled = dep_pivot.fillna(0.0)
    top_k_sum = np.sort(dep_filled.values, axis=1)[:, ::-1][:, :K].sum(axis=1)
    out["Multiple Systems"] = np.minimum(90.0, top_k_sum)
    out["Multiple Systems__hot_dr"] = dr_pivot.mean(axis=1).fillna(dr_site_rate.mean()).values

    out.index.name = "policy_id"
    return out
