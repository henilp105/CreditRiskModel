"""Out-of-time probability calibration and Bayes prior-odds correction.

Platt scaling and isotonic regression are fit on the OOT validation scores only.
When the training sample changes the negative-class rate by a factor ``r``
(Amex keeps 5% of negatives, so ``r = 0.05``), population log-odds are::

    logit(p_true) = logit(p_sample) + ln(r)

Rank order is invariant to this shift. Brier score and ECL are not.
"""

from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression


def _logit(probability: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(probability, dtype=float), 1e-6, 1.0 - 1e-6)
    return np.log(clipped) - np.log1p(-clipped)


def adjust_prior_odds(probability: np.ndarray, negative_sampling_rate: float) -> np.ndarray:
    rate = float(negative_sampling_rate)
    if not 0 < rate <= 1:
        raise ValueError("negative sampling rate r must satisfy 0 < r <= 1")
    sample = np.clip(np.asarray(probability, dtype=float), 1e-12, 1 - 1e-12)
    if np.isclose(rate, 1.0):
        return sample
    logit = np.log(sample) - np.log1p(-sample) + np.log(rate)
    return 1.0 / (1.0 + np.exp(-logit))


class PlattCalibrator:
    def __init__(self) -> None:
        self._model = LogisticRegression(C=1.0, solver="lbfgs", max_iter=500)
        self.n_samples_ = 0

    def fit(self, scores: np.ndarray, y: np.ndarray) -> PlattCalibrator:
        self._check(y)
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            self._model.fit(_logit(scores).reshape(-1, 1), np.asarray(y).astype(int))
        self.n_samples_ = int(len(y))
        return self

    def predict(self, scores: np.ndarray) -> np.ndarray:
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            return self._model.predict_proba(_logit(scores).reshape(-1, 1))[:, 1]

    @staticmethod
    def _check(y: np.ndarray) -> None:
        classes = set(np.asarray(y).astype(int).tolist())
        if classes != {0, 1}:
            raise ValueError("Platt scaling needs both classes in the OOT validation split")


class IsotonicCalibrator:
    def __init__(self) -> None:
        self._model = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        self.n_samples_ = 0

    def fit(self, scores: np.ndarray, y: np.ndarray) -> IsotonicCalibrator:
        target = np.asarray(y).astype(int)
        if set(target.tolist()) != {0, 1}:
            raise ValueError("isotonic calibration needs both classes in the OOT validation split")
        self._model.fit(np.asarray(scores, dtype=float), target)
        self.n_samples_ = int(len(target))
        return self

    def predict(self, scores: np.ndarray) -> np.ndarray:
        return np.asarray(self._model.predict(np.asarray(scores, dtype=float)), dtype=float)


def fit_calibrators(scores: np.ndarray, y: np.ndarray) -> dict[str, PlattCalibrator | IsotonicCalibrator]:
    return {
        "platt": PlattCalibrator().fit(scores, y),
        "isotonic": IsotonicCalibrator().fit(scores, y),
    }
