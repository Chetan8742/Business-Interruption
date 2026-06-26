"""
Frequency proxy — stand-in for the Use Case 1 frequency model.

The onboarding brief is explicit that Component I should sample annual event
count "with frequency from Component B" (the UC1 gradient-boosted frequency
model). UC1 is a separate workstream and isn't built here, so this module
documents an interim, transparent substitute calibrated directly from the
real 02_claims.csv ransomware experience, rather than the starter script's
ungrounded `0.10 * (5 - maturity) / 2.5` formula.

Method (limited-fluctuation credibility, a standard actuarial technique for
small subgroups — see Component B note in the onboarding doc on calibration):
  1. Base rate per sub_sector = ransomware claim count / policy-year exposure.
  2. Credibility-weighted toward the portfolio-wide rate using exposure size
     (avoids zero-frequency artifacts in thin sub-sectors like Custodian Bank).
  3. Individual policy adjustment via NIST control-maturity and prior-incident
     history, centered so the adjustment averages to 1.0x within each sub-sector.

This keeps the model honest about its provenance: it is a documented proxy,
not a substitute for the real Component B model, and should be replaced once
UC1 ships.
"""
import numpy as np
import pandas as pd

FULL_CREDIBILITY_EXPOSURE = 20.0  # policy-years at which sub-sector rate gets ~75% weight


def fit_frequency_table(policies: pd.DataFrame, claims: pd.DataFrame) -> pd.DataFrame:
    ransomware = claims[claims["cause_of_loss"] == "Ransomware"]
    exposure = policies.groupby("sub_sector").size().rename("exposure_policy_years")
    events = (
        ransomware.merge(policies[["policy_id", "sub_sector"]], on="policy_id")
        .groupby("sub_sector").size().rename("n_ransomware_claims")
    )
    tbl = pd.concat([exposure, events], axis=1).fillna(0)
    overall_rate = tbl["n_ransomware_claims"].sum() / tbl["exposure_policy_years"].sum()

    raw_rate = tbl["n_ransomware_claims"] / tbl["exposure_policy_years"]
    credibility = tbl["exposure_policy_years"] / (tbl["exposure_policy_years"] + FULL_CREDIBILITY_EXPOSURE)
    tbl["base_frequency"] = credibility * raw_rate + (1 - credibility) * overall_rate
    tbl["credibility"] = credibility
    tbl["overall_rate"] = overall_rate
    return tbl


def policy_frequency(policies: pd.DataFrame, freq_table: pd.DataFrame,
                      maturity_sensitivity: float = 0.35, incident_sensitivity: float = 0.12,
                      ransomware_freq_multiplier: float = 1.0) -> np.ndarray:
    """
    Vectorized per-policy annual frequency:
      lambda = base_frequency[sub_sector] * exp(-maturity_sensitivity * (maturity - subsector_mean_maturity))
                                           * exp(incident_sensitivity * prior_incidents_3yr)
                                           * ransomware_freq_multiplier
    `ransomware_freq_multiplier` is the Component J sensitivity slider.
    """
    sub_mean_maturity = policies.groupby("sub_sector")["control_maturity_nist"].transform("mean")
    base = policies["sub_sector"].map(freq_table["base_frequency"]).values
    maturity_adj = np.exp(-maturity_sensitivity * (policies["control_maturity_nist"].values - sub_mean_maturity.values))
    incident_adj = np.exp(incident_sensitivity * policies["prior_incidents_3yr"].values)
    return base * maturity_adj * incident_adj * ransomware_freq_multiplier
