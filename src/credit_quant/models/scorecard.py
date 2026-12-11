"""WoE logistic scorecard, integer points, and adverse-action reason codes.

Points use the standard PDO scaling. With ``base_odds`` defined as goods per bad::

    factor = PDO / ln(2)
    offset = base_score - factor * ln(base_odds)
    score = offset - factor * logit(PD)

A higher score is safer. Reason codes are the attributes with the largest
positive contribution to the default log-odds.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression


class WoEScorecard:
    def __init__(self, pdo: float = 20.0, base_score: float = 600.0, base_odds: float = 50.0):
        self.pdo = float(pdo)
        self.base_score = float(base_score)
        self.base_odds = float(base_odds)
        self.model = LogisticRegression(C=0.5, solver="lbfgs", max_iter=500)
        self.features_: list[str] = []
        self.coef_: np.ndarray | None = None
        self.intercept_: float = 0.0

    @property
    def factor(self) -> float:
        return self.pdo / np.log(2.0)

    @property
    def offset(self) -> float:
        return self.base_score - self.factor * np.log(self.base_odds)

    def fit(self, woe: pd.DataFrame, y: pd.Series | np.ndarray) -> WoEScorecard:
        self.features_ = [
            column for column in woe.columns if float(np.nanstd(woe[column].to_numpy(dtype=float))) > 1e-8
        ]
        if not self.features_:
            raise ValueError("every WoE column is constant on the in-time sample")
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            self.model.fit(woe[self.features_], np.asarray(y).astype(int))
        self.coef_ = np.asarray(self.model.coef_, dtype=float).ravel()
        self.intercept_ = float(self.model.intercept_[0])
        return self

    def predict_proba(self, woe: pd.DataFrame) -> np.ndarray:
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            return self.model.predict_proba(woe[self.features_])[:, 1]

    def points(self, woe: pd.DataFrame) -> pd.DataFrame:
        if self.coef_ is None:
            raise RuntimeError("scorecard is not fit")
        matrix = woe[self.features_].to_numpy(dtype=float)
        per_feature = -self.factor * matrix * self.coef_
        intercept_points = self.offset - self.factor * self.intercept_
        frame = pd.DataFrame(per_feature, index=woe.index, columns=[f"{name}_points" for name in self.features_])
        frame["intercept_points"] = intercept_points
        frame["score"] = per_feature.sum(axis=1) + intercept_points
        return frame

    def reason_codes(self, woe: pd.DataFrame, top_k: int = 4) -> list[list[dict]]:
        """Adverse-action codes ordered by contribution to default log-odds."""
        if self.coef_ is None:
            raise RuntimeError("scorecard is not fit")
        matrix = woe[self.features_].to_numpy(dtype=float)
        contribution = matrix * self.coef_
        point_contribution = -self.factor * contribution
        codes: list[list[dict]] = []
        for row_contrib, row_points in zip(contribution, point_contribution, strict=True):
            order = np.argsort(-row_contrib)[:top_k]
            codes.append(
                [
                    {
                        "feature": self.features_[int(index)].removesuffix("_woe"),
                        "log_odds_contribution": float(row_contrib[int(index)]),
                        "points": float(row_points[int(index)]),
                    }
                    for index in order
                    if row_contrib[int(index)] > 0
                ]
            )
        return codes
