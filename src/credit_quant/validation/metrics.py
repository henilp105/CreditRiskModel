"""Four-pillar SR 11-7 metrics: discrimination, calibration, stability, rank order.

``gini_stability`` reports the slope of periodic Gini, ``falling_rate = min(0, slope)``,
and the standard deviation of the linear-trend residuals. The Home Credit
competition applied scalar weights to those terms; those weights were not part
of the specification used here, so the composite below is the unweighted sum
and is labelled as such.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import chi2
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def gini_coefficient(y: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y).astype(int)
    scores = np.asarray(scores, dtype=float)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(2.0 * roc_auc_score(y, scores) - 1.0)


def ks_statistic(y: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y).astype(int)
    scores = np.asarray(scores, dtype=float)
    n_bad = int(y.sum())
    n_good = int(len(y) - n_bad)
    if n_bad == 0 or n_good == 0:
        return float("nan")
    order = np.argsort(scores)
    ordered = y[order]
    cdf_bad = np.cumsum(ordered) / n_bad
    cdf_good = np.cumsum(1 - ordered) / n_good
    return float(np.max(np.abs(cdf_bad - cdf_good)))


def recall_at_fpr(y: np.ndarray, scores: np.ndarray, target_fpr: float = 0.01) -> float:
    y = np.asarray(y).astype(int)
    scores = np.asarray(scores, dtype=float)
    negatives = scores[y == 0]
    if len(negatives) == 0 or y.sum() == 0:
        return float("nan")
    threshold = np.quantile(negatives, 1.0 - target_fpr)
    captured = (scores >= threshold) & (y == 1)
    return float(captured.sum() / y.sum())


def expected_calibration_error(y: np.ndarray, probability: np.ndarray, n_bins: int = 10) -> float:
    y = np.asarray(y).astype(float)
    probability = np.asarray(probability, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    error = 0.0
    for index in range(n_bins):
        right = probability <= edges[index + 1] if index == n_bins - 1 else probability < edges[index + 1]
        mask = (probability >= edges[index]) & right
        if not np.any(mask):
            continue
        error += float(mask.mean()) * abs(float(y[mask].mean()) - float(probability[mask].mean()))
    return error


def hosmer_lemeshow(y: np.ndarray, probability: np.ndarray, n_bins: int = 10) -> dict[str, float]:
    """Decile reliability chi-square. Bins with no observations are dropped."""
    y = np.asarray(y).astype(float)
    probability = np.asarray(probability, dtype=float)
    try:
        decile = pd.Series(pd.qcut(probability, n_bins, labels=False, duplicates="drop"))
    except ValueError:
        return {"statistic": float("nan"), "pvalue": float("nan"), "df": 0}
    statistic = 0.0
    used = 0
    for bin_id in sorted(set(decile.dropna().astype(int))):
        mask = np.asarray(decile == bin_id)
        observed = float(y[mask].sum())
        expected = float(probability[mask].sum())
        count = int(mask.sum())
        variance = expected * (1.0 - expected / count) if count else 0.0
        if variance <= 1e-12:
            continue
        statistic += (observed - expected) ** 2 / variance
        used += 1
    degrees = max(used - 2, 0)
    pvalue = float(chi2.sf(statistic, degrees)) if degrees else float("nan")
    return {"statistic": float(statistic), "pvalue": pvalue, "df": degrees}


def discrimination_report(y: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    y = np.asarray(y).astype(int)
    scores = np.asarray(scores, dtype=float)
    auc = float(roc_auc_score(y, scores)) if len(np.unique(y)) > 1 else float("nan")
    return {
        "roc_auc": auc,
        "gini": float(2.0 * auc - 1.0) if np.isfinite(auc) else float("nan"),
        "ks": ks_statistic(y, scores),
        "pr_auc": float(average_precision_score(y, scores)) if len(np.unique(y)) > 1 else float("nan"),
        "recall_at_1pct_fpr": recall_at_fpr(y, scores, 0.01),
    }


def calibration_report(y: np.ndarray, probability: np.ndarray) -> dict[str, float]:
    hl = hosmer_lemeshow(y, probability)
    return {
        "brier": float(brier_score_loss(np.asarray(y).astype(int), np.asarray(probability, dtype=float))),
        "ece": expected_calibration_error(y, probability),
        "hosmer_lemeshow": hl["statistic"],
        "hosmer_lemeshow_pvalue": hl["pvalue"],
    }


def population_stability_index(expected: np.ndarray, actual: np.ndarray, n_bins: int = 10) -> float:
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, n_bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges = edges.astype(float)
    edges[0] = -np.inf
    edges[-1] = np.inf
    expected_counts = np.histogram(expected, bins=edges)[0].astype(float)
    actual_counts = np.histogram(actual, bins=edges)[0].astype(float)
    expected_share = expected_counts / expected_counts.sum()
    actual_share = actual_counts / max(actual_counts.sum(), 1.0)
    expected_share = np.clip(expected_share, 1e-6, None)
    actual_share = np.clip(actual_share, 1e-6, None)
    expected_share = expected_share / expected_share.sum()
    actual_share = actual_share / actual_share.sum()
    return float(np.sum((actual_share - expected_share) * np.log(actual_share / expected_share)))


def characteristic_stability_index(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    n_bins: int = 10,
) -> dict[str, float]:
    shared = [col for col in reference.columns if col in current.columns]
    return {col: population_stability_index(reference[col].to_numpy(), current[col].to_numpy(), n_bins) for col in shared}


def gini_stability(periodic_gini: np.ndarray | list[float]) -> dict[str, float]:
    series = np.asarray(periodic_gini, dtype=float)
    series = series[np.isfinite(series)]
    if len(series) < 3:
        return {
            "mean_gini": float(np.mean(series)) if len(series) else float("nan"),
            "slope": float("nan"),
            "falling_rate": float("nan"),
            "residual_std": float("nan"),
            "composite_unweighted": float("nan"),
        }
    time = np.arange(len(series), dtype=float)
    slope, intercept = np.polyfit(time, series, 1)
    if abs(slope) < 1e-10:
        slope = 0.0
    residual = series - (slope * time + intercept)
    residual_std = float(np.std(residual, ddof=1))
    falling_rate = float(min(0.0, slope))
    mean_gini = float(np.mean(series))
    return {
        "mean_gini": mean_gini,
        "slope": float(slope),
        "falling_rate": falling_rate,
        "residual_std": residual_std,
        "composite_unweighted": mean_gini + falling_rate - residual_std,
    }


def periodic_gini(y: np.ndarray, scores: np.ndarray, period: np.ndarray) -> list[dict]:
    rows = []
    for key in pd.unique(period):
        mask = np.asarray(period == key)
        if mask.sum() < 20 or len(np.unique(y[mask])) < 2:
            continue
        rows.append({"period": key if not hasattr(key, "isoformat") else str(key), "gini": gini_coefficient(y[mask], scores[mask]), "n": int(mask.sum())})
    return rows


def rank_order_table(y: np.ndarray, scores: np.ndarray, n_grades: int = 10) -> pd.DataFrame:
    """Grade 0 is the safest band. Realised bad rate should not fall as grade worsens."""
    y = np.asarray(y).astype(float)
    scores = np.asarray(scores, dtype=float)
    try:
        grade = pd.qcut(scores, n_grades, labels=False, duplicates="drop")
    except ValueError:
        grade = pd.Series(np.zeros(len(scores), dtype=int))
    frame = pd.DataFrame({"grade": grade, "y": y, "score": scores})
    table = frame.groupby("grade", dropna=True).agg(n=("y", "size"), bad_rate=("y", "mean"), mean_score=("score", "mean"))
    table = table.reset_index()
    rates = table["bad_rate"].to_numpy()
    reversals = [bool(rates[i] > rates[i + 1] + 1e-12) for i in range(len(rates) - 1)]
    table["reversal_vs_next"] = reversals + [False]
    return table


def vintage_central_tendency(y: np.ndarray, probability: np.ndarray, vintage: np.ndarray) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "vintage": np.asarray(vintage).astype(str),
            "y": np.asarray(y).astype(float),
            "p": np.asarray(probability, dtype=float),
        }
    )
    summary = frame.groupby("vintage").agg(n=("y", "size"), observed=("y", "mean"), predicted=("p", "mean"))
    summary["gap"] = summary["predicted"] - summary["observed"]
    return summary.reset_index()
