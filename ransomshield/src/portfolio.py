"""
Portfolio-level orchestration.

Ties every component together:
  load data -> flag data-quality issues -> fit downtime distributions (F)
  -> build calendar (G) -> calibrate frequency (B-proxy) -> simulate every
  policy (I) -> compute premiums (pricing engine) -> assemble the output table.

This is the module both `fit_pipeline.py` (batch / reproducible run) and
`app.py` (interactive dashboard, via st.cache_data) import from, so the two
never drift out of sync.
"""
import numpy as np
import pandas as pd

from . import data_loader as dl
from .downtime_models import fit_downtime_distributions
from .calendar_multiplier import build_calendar, BASE_MULTIPLIERS
from .frequency import fit_frequency_table, policy_frequency
from .monte_carlo import simulate_policy, SimParams
from .pricing import loss_metrics, technical_premium
from .regulatory_overlay import regulator_to_class


class Engine:
    def __init__(self):
        self.policies, self.claims, self.sysrec, self.outages = dl.load_raw()
        self.policies = dl.flag_regulator_subsector_mismatches(self.policies)
        self.dep_table = dl.build_policy_system_dependency(self.policies, self.sysrec)
        self.dists = fit_downtime_distributions(self.outages)
        self.calendar = build_calendar(mults=BASE_MULTIPLIERS)
        self.freq_table = fit_frequency_table(self.policies, self.claims)
        self.policies = self.policies.assign(
            regulator_class=regulator_to_class(self.policies["primary_regulator"].values)
        )

    def lambdas(self, **freq_kwargs) -> np.ndarray:
        return policy_frequency(self.policies, self.freq_table, **freq_kwargs)

    def simulate_one(self, policy_id: str, params: SimParams, freq_kwargs: dict = None,
                      maturity_override: float = None, regulator_override: str = None) -> dict:
        """Single-account deep dive. Accepts what-if overrides for the Component J
        sensitivity sliders (control maturity, regulator) without mutating the book."""
        freq_kwargs = freq_kwargs or {}
        row = self.policies.loc[self.policies["policy_id"] == policy_id].iloc[0].copy()
        if maturity_override is not None:
            row["control_maturity_nist"] = maturity_override
        if regulator_override is not None:
            row["primary_regulator"] = regulator_override
            row["regulator_class"] = dl.REGULATOR_CLASS.get(regulator_override, "state")

        # Sub-sector mean maturity for centering stays anchored to the real book —
        # a single what-if account shouldn't shift its own peer-group baseline.
        sub_mean_maturity = self.policies.loc[
            self.policies["sub_sector"] == row["sub_sector"], "control_maturity_nist"
        ].mean()
        lam = self._policy_frequency_single(row, sub_mean_maturity, **freq_kwargs)

        dep_row = self.dep_table.loc[policy_id]
        result = simulate_policy(
            lam=lam, regulator_class=row["regulator_class"], sub_sector=row["sub_sector"],
            revenue_mm=float(row["revenue_mm"]), dependency_row=dep_row,
            dists=self.dists, calendar=self.calendar, params=params,
        )
        result["lambda"] = lam
        result["policy_row"] = row
        return result

    def _policy_frequency_single(self, row, sub_mean_maturity, maturity_sensitivity=0.35,
                                  incident_sensitivity=0.12, ransomware_freq_multiplier=1.0) -> float:
        base = self.freq_table.loc[row["sub_sector"], "base_frequency"]
        maturity_adj = np.exp(-maturity_sensitivity * (row["control_maturity_nist"] - sub_mean_maturity))
        incident_adj = np.exp(incident_sensitivity * row["prior_incidents_3yr"])
        return base * maturity_adj * incident_adj * ransomware_freq_multiplier

    def simulate_portfolio(self, params: SimParams, freq_kwargs: dict = None,
                            policy_ids: list = None) -> pd.DataFrame:
        """Batch run across the (optionally filtered) book. Each policy gets its
        own vectorized simulation; this loop is over policies only, never sims."""
        freq_kwargs = freq_kwargs or {}
        pol = self.policies if policy_ids is None else self.policies[self.policies["policy_id"].isin(policy_ids)]
        lambdas = policy_frequency(pol, self.freq_table, **freq_kwargs)

        rows = []
        for lam, (_, row) in zip(lambdas, pol.iterrows()):
            dep_row = self.dep_table.loc[row["policy_id"]]
            sim = simulate_policy(
                lam=float(lam), regulator_class=row["regulator_class"], sub_sector=row["sub_sector"],
                revenue_mm=float(row["revenue_mm"]), dependency_row=dep_row,
                dists=self.dists, calendar=self.calendar, params=params,
            )
            metrics = loss_metrics(sim["losses"])
            premium = technical_premium(metrics["mean"], params.risk_load, params.expense_ratio)
            rows.append({
                "policy_id": row["policy_id"], "insured_id": row["insured_id"],
                "sub_sector": row["sub_sector"], "primary_regulator": row["primary_regulator"],
                "core_banking_vendor": row["core_banking_vendor"], "revenue_mm": row["revenue_mm"],
                "control_maturity_nist": row["control_maturity_nist"], "lambda_annual": lam,
                "expected_bi_loss": metrics["mean"], "var_95": metrics["var_95"], "var_99": metrics["var_99"],
                "tvar_95": metrics["tvar_95"], "tvar_99": metrics["tvar_99"],
                "bi_technical_premium": premium, "charged_premium_total": row["premium_usd"],
                **{f"contrib_{k}": v for k, v in sim["breakdown"].items()},
            })
        return pd.DataFrame(rows)
