"""IFRS 9 point-in-time PD term structure and scenario-weighted lifetime ECL.

Through-the-cycle PDs shift with a macro credit-cycle index ``Z(t)``. A positive
``Z`` is a benign state and lowers the conditional default probability::

    PD_PIT(t) = Phi( (Phi^{-1}(PD_TTC) - sqrt(rho) Z(t)) / sqrt(1-rho) )

``PD_PIT(t)`` is the conditional hazard given survival to the start of period t.
Marginal default probability is that hazard times the survival probability.
Scenario weights are applied to ECL after the non-linear lifetime sum, not to
the PDs before discounting.

Stage assignment uses the 30-days-past-due rebuttable presumption for a
significant increase in credit risk, a configurable origination-PD multiple,
and Stage 3 when the exposure is credit-impaired or 90 days past due.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm

from credit_quant.risk.basel_irb import asset_correlation


def pit_hazard(pd_ttc: np.ndarray | float, rho: np.ndarray | float, z: float) -> np.ndarray:
    probability = np.clip(np.atleast_1d(np.asarray(pd_ttc, dtype=float)), 1e-8, 1.0 - 1e-8)
    correlation = np.clip(np.atleast_1d(np.asarray(rho, dtype=float)), 1e-8, 1.0 - 1e-8)
    numerator = norm.ppf(probability) - np.sqrt(correlation) * z
    return norm.cdf(numerator / np.sqrt(1.0 - correlation))


def hazard_path(
    pd_ttc: np.ndarray | float,
    z_path: np.ndarray,
    exposure: str = "other_retail",
) -> np.ndarray:
    """Conditional hazards with shape (n_loans, T)."""
    probability = np.atleast_1d(np.asarray(pd_ttc, dtype=float))
    rho = asset_correlation(probability, exposure)
    z_path = np.asarray(z_path, dtype=float)
    hazards = [pit_hazard(probability, rho, float(z_t)) for z_t in z_path]
    return np.column_stack(hazards)


def marginal_default_probability(hazards: np.ndarray) -> np.ndarray:
    """Unconditional marginal PD. ``hazards`` has shape (n, T) or (T,)."""
    hazards = np.asarray(hazards, dtype=float)
    single = hazards.ndim == 1
    if single:
        hazards = hazards.reshape(1, -1)
    survival = np.cumprod(1.0 - hazards, axis=1)
    prior_survival = np.concatenate([np.ones((hazards.shape[0], 1)), survival[:, :-1]], axis=1)
    marginal = hazards * prior_survival
    return marginal.ravel() if single else marginal


def discount_factors(eir: float, horizon: int) -> np.ndarray:
    periods = np.arange(1, horizon + 1, dtype=float)
    return (1.0 + eir) ** (-periods)


def lifetime_ecl_from_hazards(
    hazards: np.ndarray,
    lgd: float | np.ndarray,
    ead: float | np.ndarray,
    eir: float,
    horizon: int | None = None,
) -> np.ndarray:
    """ECL for one macro path. ``horizon`` truncates to 12-month (1) or lifetime."""
    marginal = marginal_default_probability(hazards)
    if marginal.ndim == 1:
        marginal = marginal.reshape(1, -1)
    if horizon is not None:
        marginal = marginal[:, :horizon]
    factors = discount_factors(eir, marginal.shape[1])
    lgd_arr = np.atleast_1d(np.asarray(lgd, dtype=float))
    ead_arr = np.atleast_1d(np.asarray(ead, dtype=float))
    if lgd_arr.size == 1:
        lgd_arr = np.full(marginal.shape[0], float(lgd_arr[0]))
    if ead_arr.size == 1:
        ead_arr = np.full(marginal.shape[0], float(ead_arr[0]))
    loss = marginal * lgd_arr[:, None] * ead_arr[:, None] * factors[None, :]
    return loss.sum(axis=1)


def scenario_weighted_ecl(
    pd_ttc: np.ndarray | float,
    scenarios: list[tuple[float, np.ndarray]],
    lgd: float | np.ndarray,
    ead: float | np.ndarray,
    eir: float,
    exposure: str = "other_retail",
    horizon: int | None = None,
) -> np.ndarray:
    """Weight lifetime ECL across scenarios. Weights multiply ECL, not PD."""
    weighted = None
    for weight, z_path in scenarios:
        hazards = hazard_path(pd_ttc, z_path, exposure=exposure)
        ecl = lifetime_ecl_from_hazards(hazards, lgd, ead, eir, horizon=horizon)
        weighted = weight * ecl if weighted is None else weighted + weight * ecl
    if weighted is None:
        raise ValueError("at least one macro scenario is required")
    return weighted


def assign_stage(
    days_past_due: np.ndarray | float,
    pd_current: np.ndarray | float,
    pd_origination: np.ndarray | float,
    credit_impaired: np.ndarray | bool = False,
    sicr_dpd: int = 30,
    stage3_dpd: int = 90,
    sicr_pd_multiple: float = 3.0,
) -> np.ndarray:
    """Return IFRS 9 stages 1, 2, or 3."""
    dpd = np.atleast_1d(np.asarray(days_past_due, dtype=float))
    current = np.atleast_1d(np.asarray(pd_current, dtype=float))
    origin = np.clip(np.atleast_1d(np.asarray(pd_origination, dtype=float)), 1e-8, None)
    impaired = np.atleast_1d(np.asarray(credit_impaired, dtype=bool))
    if impaired.size == 1 and dpd.size > 1:
        impaired = np.full(dpd.shape, bool(impaired[0]))
    stage = np.ones(dpd.shape, dtype=int)
    significant = (dpd >= sicr_dpd) | (current >= sicr_pd_multiple * origin)
    stage[significant] = 2
    stage[(dpd >= stage3_dpd) | impaired] = 3
    return stage


def staged_ecl(
    pd_ttc: np.ndarray | float,
    scenarios: list[tuple[float, np.ndarray]],
    stage: np.ndarray,
    lgd: float | np.ndarray,
    ead: float | np.ndarray,
    eir: float,
    exposure: str = "other_retail",
) -> np.ndarray:
    """Stage 1 uses 12-month ECL, Stage 2 lifetime ECL, Stage 3 a discounted LGD."""
    stage = np.atleast_1d(np.asarray(stage, dtype=int))
    twelve_month = scenario_weighted_ecl(pd_ttc, scenarios, lgd, ead, eir, exposure=exposure, horizon=1)
    lifetime = scenario_weighted_ecl(pd_ttc, scenarios, lgd, ead, eir, exposure=exposure, horizon=None)
    lgd_arr = np.atleast_1d(np.asarray(lgd, dtype=float))
    ead_arr = np.atleast_1d(np.asarray(ead, dtype=float))
    if lgd_arr.size == 1:
        lgd_arr = np.full(stage.shape, float(lgd_arr[0]))
    if ead_arr.size == 1:
        ead_arr = np.full(stage.shape, float(ead_arr[0]))
    stage3 = lgd_arr * ead_arr / (1.0 + eir)
    ecl = np.where(stage == 1, twelve_month, lifetime)
    return np.where(stage == 3, stage3, ecl)
