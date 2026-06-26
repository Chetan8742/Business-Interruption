"""
Cost-component ratios, calibrated directly from 06_outage_events.csv rather
than the starter script's hardcoded guesses (0.35x extra expense, $4k/hr
restoration, etc.). Each BI cost component is modeled as a multiplicative
ratio of lost revenue, with lognormal noise sized to the observed dispersion
of that ratio in the historical sample (noise is clipped to avoid pathological
draws from the handful of low-lost-revenue outlier rows in the mock data).

  extra_expense  = lost_revenue * ratio   (ratio ~ lognormal, mean 0.41)
  forensics      = lost_revenue * ratio   (ratio ~ lognormal, mean 0.18)
  restoration    = lost_revenue * ratio   (ratio ~ lognormal, mean 0.24)

These ratios pool all BI-causing perils (not ransomware-only) because the
ransomware-only subsample (75 events) is too thin to calibrate three separate
ratios reliably — documented limitation, see MODEL_DOCUMENTATION.md.
"""
import numpy as np

CALIBRATED_RATIOS = {
    "extra_expense": {"mean": 0.414, "log_sigma": 0.24},
    "forensics": {"mean": 0.185, "log_sigma": 0.34},
    "restoration": {"mean": 0.234, "log_sigma": 0.40},
}

NOISE_CLIP = (0.15, 6.0)  # multiplicative noise floor/ceiling


def sample_cost_components(lost_revenue: np.ndarray, rng: np.random.Generator) -> dict:
    out = {}
    for name, params in CALIBRATED_RATIOS.items():
        # lognormal centered so E[multiplicative noise] == 1.0
        sigma = params["log_sigma"]
        noise = np.exp(rng.normal(-0.5 * sigma**2, sigma, size=lost_revenue.shape))
        noise = np.clip(noise, *NOISE_CLIP)
        out[name] = lost_revenue * params["mean"] * noise
    return out
