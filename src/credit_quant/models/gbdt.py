"""Monotonic LightGBM and XGBoost, plus an unconstrained LightGBM comparator.

``monotone_constraints`` follow the economic sign of default risk: +1 means the
predicted PD is non-decreasing in the feature. Early stopping watches OOT
validation AUC and never sees the holdout.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def constraint_vector(columns: list[str], monotone: dict[str, int]) -> list[int]:
    vector = []
    for column in columns:
        base = column.removesuffix("_sentinel").removesuffix("_missing")
        if column.endswith("_sentinel") or column.endswith("_missing"):
            vector.append(0)
        else:
            vector.append(int(monotone.get(base, monotone.get(column, 0))))
    return vector


def prepare_gbdt_frame(
    frame: pd.DataFrame,
    special_codes: dict[str, list[float]],
    mnar_columns: list[str],
) -> pd.DataFrame:
    """Isolate sentinel codes and MNAR flags without imputing them away."""
    prepared = frame.copy()
    for column, codes in special_codes.items():
        if column not in prepared.columns:
            continue
        numeric = pd.to_numeric(prepared[column], errors="coerce")
        sentinel = numeric.isin([float(code) for code in codes])
        prepared[f"{column}_sentinel"] = sentinel.astype(float)
        numeric = numeric.mask(sentinel, np.nan)
        prepared[column] = numeric
    for column in mnar_columns:
        if column not in prepared.columns:
            continue
        prepared[f"{column}_missing"] = prepared[column].isna().astype(float)
    for column in prepared.columns:
        prepared[column] = pd.to_numeric(prepared[column], errors="coerce")
    return prepared


def winsorize_caps(train: pd.DataFrame, upper: float = 0.995) -> dict[str, float]:
    caps = {}
    for column in train.columns:
        series = train[column].to_numpy(dtype=float)
        finite = series[np.isfinite(series)]
        if len(finite) == 0:
            continue
        caps[column] = float(np.quantile(finite, upper))
    return caps


def apply_caps(frame: pd.DataFrame, caps: dict[str, float]) -> pd.DataFrame:
    capped = frame.copy()
    for column, cap in caps.items():
        if column in capped.columns:
            capped[column] = np.minimum(capped[column].to_numpy(dtype=float), cap)
    return capped


def _fit_kwargs_lgbm() -> dict[str, Any]:
    import lightgbm as lgb

    return {
        "callbacks": [lgb.early_stopping(20, verbose=False), lgb.log_evaluation(period=0)],
    }


def train_lightgbm(
    x_train: pd.DataFrame,
    y_train: np.ndarray,
    x_val: pd.DataFrame,
    y_val: np.ndarray,
    monotone: list[int] | None,
    seed: int = 42,
    n_estimators: int = 200,
) -> Any:
    import lightgbm as lgb

    model = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=n_estimators,
        learning_rate=0.05,
        num_leaves=15,
        min_child_samples=20,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        random_state=seed,
        n_jobs=1,
        verbosity=-1,
        monotone_constraints=monotone,
    )
    model.fit(
        x_train,
        y_train,
        eval_X=x_val,
        eval_y=y_val,
        eval_metric="auc",
        **_fit_kwargs_lgbm(),
    )
    return model


def train_xgboost(
    x_train: pd.DataFrame,
    y_train: np.ndarray,
    x_val: pd.DataFrame,
    y_val: np.ndarray,
    monotone: list[int] | None,
    seed: int = 42,
    n_estimators: int = 200,
) -> Any:
    import xgboost as xgb

    model = xgb.XGBClassifier(
        objective="binary:logistic",
        n_estimators=n_estimators,
        learning_rate=0.05,
        max_depth=3,
        min_child_weight=5,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        eval_metric="auc",
        early_stopping_rounds=20,
        monotone_constraints=tuple(monotone) if monotone is not None else None,
        random_state=seed,
        n_jobs=1,
        verbosity=0,
    )
    model.fit(x_train, y_train, eval_set=[(x_val, y_val)], verbose=False)
    return model


def predict_pd(model: Any, frame: pd.DataFrame) -> np.ndarray:
    return np.asarray(model.predict_proba(frame)[:, 1], dtype=float)


def tree_shap_values(model: Any, frame: pd.DataFrame) -> np.ndarray:
    """TreeSHAP on the supplied rows. Pass an out-of-time slice, not the training fit."""
    import shap

    explainer = shap.TreeExplainer(model)
    values = explainer.shap_values(frame)
    if isinstance(values, list):
        values = values[1] if len(values) > 1 else values[0]
    array = np.asarray(values)
    if array.ndim == 3:
        array = array[:, :, -1]
    return array


def shap_reason_codes(values: np.ndarray, columns: list[str], top_k: int = 4) -> list[list[dict]]:
    """Adverse drivers are the features with the largest positive PD contribution."""
    codes = []
    for row in values:
        order = np.argsort(-row)[:top_k]
        codes.append(
            [
                {"feature": columns[int(index)], "shap": float(row[int(index)])}
                for index in order
                if row[int(index)] > 0
            ]
        )
    return codes
