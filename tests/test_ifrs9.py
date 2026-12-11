import numpy as np
from scipy.stats import norm

from credit_quant.risk.ifrs9_ecl import (
    assign_stage,
    hazard_path,
    lifetime_ecl_from_hazards,
    pit_hazard,
    scenario_weighted_ecl,
    staged_ecl,
)


def test_benign_z_lowers_the_conditional_pd():
    # At Z=0 the formula is the median-factor conditional PD, not the unconditional TTC PD.
    pd = np.array([0.02, 0.05])
    rho = np.array([0.15, 0.15])
    at_zero = pit_hazard(pd, rho, 0.0)
    manual = norm.cdf(norm.ppf(pd) / np.sqrt(1.0 - rho))
    assert np.allclose(at_zero, manual)
    assert np.all(pit_hazard(pd, rho, 0.8) < at_zero)
    assert np.all(pit_hazard(pd, rho, -1.0) > at_zero)


def test_scenario_weights_apply_after_the_nonlinear_ecl_sum():
    pd = np.array([0.03])
    upside = np.array([0.8, 0.8, 0.8])
    downside = np.array([-1.5, -1.5, -1.5])
    weighted = scenario_weighted_ecl(pd, [(0.5, upside), (0.5, downside)], 0.45, 1.0, 0.08, exposure="residential_mortgage")
    averaged_z = scenario_weighted_ecl(pd, [(1.0, 0.5 * upside + 0.5 * downside)], 0.45, 1.0, 0.08, exposure="residential_mortgage")
    assert not np.isclose(weighted[0], averaged_z[0])


def test_stage_rules_and_horizon():
    stage = assign_stage(
        days_past_due=np.array([0, 30, 90]),
        pd_current=np.array([0.02, 0.02, 0.02]),
        pd_origination=np.array([0.02, 0.02, 0.02]),
        credit_impaired=np.array([False, False, False]),
    )
    assert stage.tolist() == [1, 2, 3]
    jumped = assign_stage(0, 0.09, 0.02, sicr_pd_multiple=3.0)
    assert jumped[0] == 2
    hazards = hazard_path(0.04, np.array([0.0, 0.0, 0.0]), exposure="residential_mortgage")
    twelve = lifetime_ecl_from_hazards(hazards, 0.4, 10.0, 0.1, horizon=1)
    lifetime = lifetime_ecl_from_hazards(hazards, 0.4, 10.0, 0.1)
    assert lifetime[0] > twelve[0]
    provision = staged_ecl(
        np.array([0.04, 0.04, 0.04]),
        [(1.0, np.array([0.0, 0.0, 0.0]))],
        stage,
        0.4,
        10.0,
        0.1,
        exposure="residential_mortgage",
    )
    assert np.isclose(provision[2], 0.4 * 10.0 / 1.1)
    assert provision[1] > provision[0]
