import numpy as np

from credit_quant.validation.metrics import (
    discrimination_report,
    expected_calibration_error,
    gini_stability,
    population_stability_index,
    rank_order_table,
)


def test_perfect_separation_and_calibration():
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    scores = np.array([0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9])
    report = discrimination_report(y, scores)
    assert report["roc_auc"] == 1
    assert report["gini"] == 1
    assert report["ks"] == 1
    assert expected_calibration_error(y, y.astype(float)) == 0


def test_psi_is_zero_for_an_identical_distribution_and_large_after_a_shift():
    rng = np.random.default_rng(4)
    base = rng.normal(0, 1, 2000)
    assert population_stability_index(base, base) < 1e-6
    assert population_stability_index(base, base + 3) > 0.25


def test_gini_stability_penalises_a_falling_path():
    path = gini_stability([0.40, 0.36, 0.32, 0.28])
    assert path["slope"] < 0
    assert path["falling_rate"] == path["slope"]
    flat = gini_stability([0.3, 0.3, 0.3, 0.3])
    assert flat["falling_rate"] == 0


def test_rank_order_break_is_flagged():
    y = np.array([0, 0, 1, 1, 0, 0, 1, 0])
    # Higher score should be riskier, but the top half is safer.
    scores = np.array([0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9])
    table = rank_order_table(y, scores, n_grades=2)
    assert bool(table["reversal_vs_next"].iloc[0])
