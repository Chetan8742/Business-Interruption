"""
Premium Calculation Engine.

Technical premium = E[Loss] * (1 + risk_load) / (1 - expense_ratio)
(same structure the onboarding doc specifies for Use Case 1's Component D,
applied here to the simulated BI loss distribution instead of an analytic
frequency x severity formula — appropriate since the Monte Carlo output
already captures the full compound distribution, correlation, and overlays).

Also supports layer-specific pricing (attachment / limit), since the starter
script explicitly calls this out as a next step ("Add layer attachment...
for tower pricing").
"""
import numpy as np


def loss_metrics(losses: np.ndarray) -> dict:
    s = np.sort(losses)
    n = len(s)
    i95, i99 = int(np.ceil(0.95 * n)) - 1, int(np.ceil(0.99 * n)) - 1
    i95, i99 = max(i95, 0), max(i99, 0)
    var95, var99 = s[i95], s[i99]
    return {
        "mean": float(s.mean()),
        "std": float(s.std()),
        "var_95": float(var95),
        "var_99": float(var99),
        "tvar_95": float(s[i95:].mean()),
        "tvar_99": float(s[i99:].mean()),
        "max": float(s[-1]),
        "median": float(s[n // 2]),
    }


def technical_premium(expected_loss: float, risk_load: float = 0.30, expense_ratio: float = 0.25) -> float:
    return expected_loss * (1 + risk_load) / (1 - expense_ratio)


def layer_premium(losses: np.ndarray, attachment: float, limit: float,
                   risk_load: float = 0.30, expense_ratio: float = 0.25) -> dict:
    """Price a specific tower layer: `limit` excess of `attachment`."""
    layered = np.clip(losses - attachment, 0, limit)
    expected = float(layered.mean())
    return {
        "expected_layer_loss": expected,
        "layer_technical_premium": technical_premium(expected, risk_load, expense_ratio),
        "probability_layer_attaches": float((losses > attachment).mean()),
        "probability_layer_exhausts": float((losses > attachment + limit).mean()),
    }
