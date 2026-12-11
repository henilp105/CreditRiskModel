import numpy as np
from sklearn.metrics import roc_auc_score

from credit_quant.models.calibration import IsotonicCalibrator, PlattCalibrator, adjust_prior_odds


def test_prior_odds_shift_for_five_percent_negative_sampling():
    adjusted = adjust_prior_odds(np.array([0.5]), 0.05)
    assert abs(adjusted[0] - (0.05 / 1.05)) < 1e-12


def test_prior_adjustment_preserves_rank_order():
    rng = np.random.default_rng(0)
    scores = rng.uniform(0.05, 0.95, 400)
    y = rng.binomial(1, 0.3, 400)
    adjusted = adjust_prior_odds(scores, 0.05)
    assert roc_auc_score(y, scores) == roc_auc_score(y, adjusted)
    assert np.all(adjusted < scores)


def test_calibrators_fit_only_on_the_rows_they_are_given():
    rng = np.random.default_rng(1)
    scores = rng.uniform(0.01, 0.9, 200)
    y = (scores + rng.normal(0, 0.1, 200) > 0.45).astype(int)
    platt = PlattCalibrator().fit(scores, y)
    iso = IsotonicCalibrator().fit(scores, y)
    assert platt.n_samples_ == 200
    assert iso.n_samples_ == 200
    assert np.all((platt.predict(scores) >= 0) & (platt.predict(scores) <= 1))
    assert np.all((iso.predict(scores) >= 0) & (iso.predict(scores) <= 1))
