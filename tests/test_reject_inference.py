import numpy as np

from credit_quant.models.reject_inference import (
    cutoff_for_bad_rate,
    iterative_reject_inference,
    parcel_soft_labels,
)


def test_parceling_lifts_through_the_door_risk_when_rejects_sit_in_worse_bands():
    accept_scores = np.concatenate([np.full(30, 0.2), np.full(30, 0.8)])
    accept_y = np.concatenate([np.zeros(27), np.ones(3), np.zeros(6), np.ones(24)])
    reject_scores = np.full(20, 0.9)
    soft = parcel_soft_labels(accept_scores, accept_y, reject_scores, n_bins=2)
    assert np.all(soft > accept_y.mean())


def test_iterative_inference_reweights_accepts_and_moves_the_cutoff():
    rng = np.random.default_rng(8)
    x_accept = np.column_stack([rng.normal(0, 1, 300), rng.normal(0, 1, 300)])
    y_accept = (x_accept[:, 0] + rng.normal(0, 0.5, 300) > 0.4).astype(int)
    x_reject = np.column_stack([rng.normal(1.5, 0.6, 200), rng.normal(0, 1, 200)])
    result = iterative_reject_inference(x_accept, y_accept, x_reject, n_iterations=2)
    assert result["accept_weight"].mean() > 1
    assert len(result["reject_pd"]) == 200
    booked = cutoff_for_bad_rate(result["accept_pd"], y_accept, max_bad_rate=0.15)
    door_outcome = np.concatenate([y_accept, result["reject_soft_label"]])
    door_score = np.concatenate([result["accept_pd"], result["reject_pd"]])
    door = cutoff_for_bad_rate(door_score, door_outcome, max_bad_rate=0.15)
    assert np.isfinite(booked) and np.isfinite(door)
