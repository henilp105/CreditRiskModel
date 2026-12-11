"""Finalized Basel III IRB capital under the Vasicek ASRF model (BCBS CRE31).

Unexpected-loss capital does **not** apply the legacy 1.06 scaling factor::

    WCDR_0.999 = Phi( (Phi^{-1}(PD) + sqrt(rho) Phi^{-1}(0.999)) / sqrt(1-rho) )
    K_base = LGD * WCDR - PD * LGD
    K = K_base * MA
    RWA = K * 12.5 * EAD

Retail exposures use MA = 1. Wholesale maturity adjustment at a stated maturity is

    b(PD) = (0.11852 - 0.05478 ln(PD))^2
    MA(M) = (1 + (M - 2.5) b) / (1 - 1.5 b)

which equals ``(1 - 1.5 b)^{-1}`` at the 2.5-year supervisory maturity.

Input floors follow CRE32: PD at 5 basis points, and LGD floors of 25% (unsecured
corporate), 5% (residential mortgage), 50% (qualifying revolving retail), and
30% (other retail). The 72.5% output floor is a bank-level comparison with
standardised RWA, exposed separately rather than baked into K.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm

PD_FLOOR = 0.0005
DOWNTURN_QUANTILE = 0.999
LGD_FLOORS = {
    "corporate": 0.25,
    "residential_mortgage": 0.05,
    "qrre": 0.50,
    "other_retail": 0.30,
}
RETAIL_EXPOSURES = {"residential_mortgage", "qrre", "other_retail"}

VASICEK_LIMITATIONS: tuple[str, ...] = (
    "A single systematic factor ignores sector concentration.",
    "Infinite portfolio granularity assumes idiosyncratic risk diversifies away.",
    "Gaussian tails have zero tail dependence.",
    "LGD is deterministic, so downturn wrong-way risk is omitted.",
)


def _as_array(values: np.ndarray | float) -> np.ndarray:
    return np.atleast_1d(np.asarray(values, dtype=float))


def apply_input_floors(
    pd: np.ndarray | float,
    lgd: np.ndarray | float,
    exposure: str,
) -> tuple[np.ndarray, np.ndarray]:
    if exposure not in LGD_FLOORS:
        raise ValueError(f"unknown exposure class: {exposure}")
    floored_pd = np.clip(_as_array(pd), PD_FLOOR, 1.0 - 1e-12)
    floored_lgd = np.maximum(_as_array(lgd), LGD_FLOORS[exposure])
    return floored_pd, floored_lgd


def asset_correlation(pd: np.ndarray | float, exposure: str) -> np.ndarray:
    """CRE31.18–31.23 retail correlations and the wholesale corporate curve."""
    probability, _ = apply_input_floors(pd, 1.0, exposure)
    if exposure == "residential_mortgage":
        return np.full_like(probability, 0.15, dtype=float)
    if exposure == "qrre":
        return np.full_like(probability, 0.04, dtype=float)
    if exposure == "other_retail":
        weight = (1.0 - np.exp(-35.0 * probability)) / (1.0 - np.exp(-35.0))
        return 0.03 * weight + 0.16 * (1.0 - weight)
    weight = (1.0 - np.exp(-50.0 * probability)) / (1.0 - np.exp(-50.0))
    return 0.12 * weight + 0.24 * (1.0 - weight)


def maturity_slope(pd: np.ndarray | float) -> np.ndarray:
    probability = np.clip(_as_array(pd), PD_FLOOR, 1.0 - 1e-12)
    return (0.11852 - 0.05478 * np.log(probability)) ** 2


def maturity_adjustment(pd: np.ndarray | float, maturity: float = 2.5, exposure: str = "corporate") -> np.ndarray:
    probability = _as_array(pd)
    if exposure in RETAIL_EXPOSURES:
        return np.ones_like(probability, dtype=float)
    slope = maturity_slope(probability)
    return (1.0 + (maturity - 2.5) * slope) / (1.0 - 1.5 * slope)


def worst_case_default_rate(
    pd: np.ndarray | float,
    rho: np.ndarray | float,
    quantile: float = DOWNTURN_QUANTILE,
) -> np.ndarray:
    probability = np.clip(_as_array(pd), 1e-12, 1.0 - 1e-12)
    correlation = np.clip(_as_array(rho), 1e-8, 1.0 - 1e-8)
    numerator = norm.ppf(probability) + np.sqrt(correlation) * norm.ppf(quantile)
    return norm.cdf(numerator / np.sqrt(1.0 - correlation))


def regulatory_capital(
    pd: np.ndarray | float,
    lgd: np.ndarray | float,
    ead: np.ndarray | float,
    exposure: str = "other_retail",
    maturity: float = 2.5,
) -> dict[str, np.ndarray]:
    """Return floored inputs, rho, WCDR, K, and RWA. K excludes the legacy 1.06 factor."""
    floored_pd, floored_lgd = apply_input_floors(pd, lgd, exposure)
    exposure_ead = _as_array(ead)
    rho = asset_correlation(floored_pd, exposure)
    wcdr = worst_case_default_rate(floored_pd, rho)
    k_base = floored_lgd * (wcdr - floored_pd)
    adjustment = maturity_adjustment(floored_pd, maturity=maturity, exposure=exposure)
    capital_k = k_base * adjustment
    rwa = capital_k * 12.5 * exposure_ead
    return {
        "pd": floored_pd,
        "lgd": floored_lgd,
        "ead": exposure_ead,
        "rho": rho,
        "wcdr": wcdr,
        "k_base": k_base,
        "ma": adjustment,
        "k": capital_k,
        "rwa": rwa,
    }


def output_floor_rwa(irb_rwa: np.ndarray | float, standardised_rwa: np.ndarray | float, floor: float = 0.725) -> np.ndarray:
    """Bank-level output floor: max(IRB RWA, 72.5% of standardised RWA)."""
    return np.maximum(_as_array(irb_rwa), floor * _as_array(standardised_rwa))
