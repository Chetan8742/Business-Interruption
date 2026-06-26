"""
Component F — Per-System Downtime Distributions.

Fits a 2-component Gaussian Mixture on log(downtime) for each outage category,
capturing the bimodal "clean recovery vs. rebuild" pattern called for in the
onboarding brief. Falls back gracefully to a single lognormal when a category
has too few historical observations for a stable 2-component fit (several
categories here have only ~35-47 events — small-sample mixture fitting needs
guardrails, not just a bare sklearn call).
"""
from dataclasses import dataclass, field
import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture

from .data_loader import ALL_EVENT_CATEGORIES, MULTI_SYSTEM_LABEL

MIN_OBS_FOR_MIXTURE = 25  # below this, a 2-component fit is too unstable to trust


@dataclass
class DowntimeDistribution:
    system_category: str
    n_obs: int
    weights: np.ndarray   # shape (2,)
    mus: np.ndarray       # shape (2,) -- mean of log(downtime) per component
    sigmas: np.ndarray    # shape (2,)
    used_mixture: bool
    empirical: np.ndarray = field(repr=False, default=None)  # raw obs, for validation plots


def fit_downtime_distributions(outages: pd.DataFrame) -> dict:
    """Returns {category: DowntimeDistribution} for every category in
    ALL_EVENT_CATEGORIES, including 'Multiple Systems'."""
    dists = {}
    for cat in ALL_EVENT_CATEGORIES:
        sub = outages.loc[outages["systems_affected"] == cat, "total_downtime_hours"].clip(lower=0.5)
        n = len(sub)
        log_dt = np.log(sub.values).reshape(-1, 1)

        if n >= MIN_OBS_FOR_MIXTURE:
            try:
                gmm = GaussianMixture(n_components=2, n_init=6, reg_covar=1e-3, random_state=42)
                gmm.fit(log_dt)
                weights = gmm.weights_.ravel()
                mus = gmm.means_.ravel()
                sigmas = np.sqrt(gmm.covariances_.ravel())
                order = np.argsort(mus)  # component 0 = faster "clean recovery", 1 = "rebuild"
                weights, mus, sigmas = weights[order], mus[order], sigmas[order]
                # Guardrail: degenerate fit (near-zero weight or sigma) -> fall back
                if weights.min() < 0.04 or sigmas.min() < 0.05:
                    raise ValueError("degenerate mixture fit")
                used_mixture = True
            except Exception:
                mu, sigma = log_dt.mean(), max(log_dt.std(), 0.3)
                weights, mus, sigmas, used_mixture = np.array([1.0, 0.0]), np.array([mu, mu]), np.array([sigma, sigma]), False
        else:
            mu, sigma = (log_dt.mean(), max(log_dt.std(), 0.3)) if n > 0 else (np.log(48), 0.8)
            weights, mus, sigmas, used_mixture = np.array([1.0, 0.0]), np.array([mu, mu]), np.array([sigma, sigma]), False

        dists[cat] = DowntimeDistribution(
            system_category=cat, n_obs=n, weights=weights, mus=mus, sigmas=sigmas,
            used_mixture=used_mixture, empirical=sub.values,
        )
    return dists


def sample_downtime(dists: dict, categories, rng: np.random.Generator,
                     cat_codes: np.ndarray = None, cat_list: list = None) -> np.ndarray:
    """
    Vectorized sampling of downtime hours.

    Two calling conventions:
      - sample_downtime(dists, categories, rng): `categories` is a string array
        (general-purpose, used e.g. by validation/notebook code).
      - sample_downtime(dists, None, rng, cat_codes=..., cat_list=...): faster
        path used by the simulation hot loop — `cat_codes` are integer indices
        into `cat_list`, avoiding a string np.unique() call per policy (this
        was the dominant cost in early profiling: ~45% of total sim time).
    """
    if cat_codes is not None:
        out = np.empty(cat_codes.shape, dtype=float)
        for i, cat in enumerate(cat_list):
            mask = cat_codes == i
            n = int(mask.sum())
            if n == 0:
                continue
            d = dists[cat]
            comp = (rng.random(n) >= d.weights[0]).astype(int)
            out[mask] = np.exp(rng.normal(d.mus[comp], d.sigmas[comp]))
        return out

    out = np.empty(categories.shape, dtype=float)
    flat_cats = categories.ravel()
    flat_out = out.ravel()
    for cat in np.unique(flat_cats):
        mask = flat_cats == cat
        d = dists[cat]
        n = mask.sum()
        comp = (rng.random(n) >= d.weights[0]).astype(int)  # 0 = clean recovery, 1 = rebuild
        mu = d.mus[comp]
        sigma = d.sigmas[comp]
        flat_out[mask] = np.exp(rng.normal(mu, sigma))
    return out.reshape(categories.shape)


def category_pdf(dist: DowntimeDistribution, x_hours: np.ndarray) -> np.ndarray:
    """Mixture PDF evaluated in hours-space (for plotting against the histogram)."""
    x_hours = np.clip(x_hours, 0.5, None)
    log_x = np.log(x_hours)
    pdf = np.zeros_like(x_hours, dtype=float)
    for w, mu, sigma in zip(dist.weights, dist.mus, dist.sigmas):
        # lognormal pdf via change of variables from the fitted normal-on-log
        pdf += w * (1.0 / (x_hours * sigma * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((log_x - mu) / sigma) ** 2)
    return pdf
