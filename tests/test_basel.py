import numpy as np
from scipy.stats import norm

from credit_quant.risk.basel_irb import (
    PD_FLOOR,
    VASICEK_LIMITATIONS,
    asset_correlation,
    maturity_adjustment,
    output_floor_rwa,
    regulatory_capital,
    worst_case_default_rate,
)


def test_corporate_correlation_and_maturity_match_cre31():
    pd = 0.01
    weight = (1 - np.exp(-50 * pd)) / (1 - np.exp(-50))
    rho = asset_correlation(pd, "corporate")[0]
    assert abs(rho - (0.12 * weight + 0.24 * (1 - weight))) < 1e-12
    slope = (0.11852 - 0.05478 * np.log(pd)) ** 2
    ma = maturity_adjustment(pd, maturity=2.5, exposure="corporate")[0]
    assert abs(ma - 1 / (1 - 1.5 * slope)) < 1e-12
    assert abs(maturity_adjustment(pd, maturity=1.0, exposure="corporate")[0] - ((1 + (1 - 2.5) * slope) / (1 - 1.5 * slope))) < 1e-12


def test_retail_correlations_and_no_maturity_adjustment():
    assert asset_correlation(0.02, "residential_mortgage")[0] == 0.15
    assert asset_correlation(0.02, "qrre")[0] == 0.04
    pd = 0.02
    weight = (1 - np.exp(-35 * pd)) / (1 - np.exp(-35))
    other = asset_correlation(pd, "other_retail")[0]
    assert abs(other - (0.03 * weight + 0.16 * (1 - weight))) < 1e-12
    assert maturity_adjustment(pd, maturity=5, exposure="qrre")[0] == 1.0


def test_capital_omits_the_legacy_106_factor_and_applies_floors():
    result = regulatory_capital(0.01, 0.45, 10_000, exposure="corporate", maturity=2.5)
    assert result["wcdr"][0] > result["pd"][0]
    assert abs(result["k"][0] - result["lgd"][0] * (result["wcdr"][0] - result["pd"][0]) * result["ma"][0]) < 1e-12
    assert abs(result["rwa"][0] - result["k"][0] * 12.5 * 10_000) < 1e-8
    floored = regulatory_capital(1e-8, 0.01, 1.0, exposure="corporate")
    assert floored["pd"][0] == PD_FLOOR
    assert floored["lgd"][0] == 0.25
    manual = worst_case_default_rate(0.01, result["rho"])
    assert abs(manual[0] - norm.cdf((norm.ppf(0.01) + np.sqrt(result["rho"][0]) * norm.ppf(0.999)) / np.sqrt(1 - result["rho"][0]))) < 1e-12


def test_output_floor_and_documented_vasicek_limits():
    assert output_floor_rwa(50, 100, floor=0.725)[0] == 72.5
    assert output_floor_rwa(90, 100)[0] == 90
    assert len(VASICEK_LIMITATIONS) == 4
