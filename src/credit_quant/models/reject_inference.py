"""Parceling and iterative propensity-reweighted reject inference.

Approved-only labels omit applicants the policy declined. Parceling assigns
each rejected application the empirical default rate of accepted loans in the
same score band. The iterative step refits that score with accepted loans
reweighted by the inverse of their approval propensity, so the through-the-door
book is not identical to the booked book.
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression


def _edges(scores: np.ndarray, n_bins: int) -> np.ndarray:
    quantiles = np.quantile(scores, np.linspace(0, 1, n_bins + 1))
    edges = np.unique(quantiles.astype(float))
    if len(edges) < 3:
        edges = np.array([np.min(scores) - 1.0, np.max(scores) + 1.0])
    edges[0] = -np.inf
    edges[-1] = np.inf
    return edges


def parcel_soft_labels(
    accepted_scores: np.ndarray,
    accepted_y: np.ndarray,
    rejected_scores: np.ndarray,
    n_bins: int = 10,
) -> np.ndarray:
    """Soft default labels for rejects, equal to the accept bad rate in-band."""
    accepted_scores = np.asarray(accepted_scores, dtype=float)
    accepted_y = np.asarray(accepted_y, dtype=float)
    rejected_scores = np.asarray(rejected_scores, dtype=float)
    edges = _edges(accepted_scores, n_bins)
    accept_bin = np.digitize(accepted_scores, edges[1:-1], right=False)
    reject_bin = np.digitize(rejected_scores, edges[1:-1], right=False)
    global_rate = float(np.mean(accepted_y))
    soft = np.empty(len(rejected_scores), dtype=float)
    for bin_id in range(len(edges) - 1):
        accept_mask = accept_bin == bin_id
        rate = float(np.mean(accepted_y[accept_mask])) if accept_mask.any() else global_rate
        soft[reject_bin == bin_id] = rate
    return soft


def approval_propensity(x_accepted: np.ndarray, x_rejected: np.ndarray) -> tuple[np.ndarray, np.ndarray, LogisticRegression]:
    x_accepted = np.asarray(x_accepted, dtype=float)
    x_rejected = np.asarray(x_rejected, dtype=float)
    design = np.vstack([x_accepted, x_rejected])
    approved = np.concatenate([np.ones(len(x_accepted)), np.zeros(len(x_rejected))])
    model = LogisticRegression(C=1.0, solver="lbfgs", max_iter=500)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        model.fit(design, approved)
    p_accept = np.clip(model.predict_proba(x_accepted)[:, 1], 0.02, 0.98)
    p_reject = np.clip(model.predict_proba(x_rejected)[:, 1], 0.02, 0.98)
    return p_accept, p_reject, model


def iterative_reject_inference(
    x_accepted: np.ndarray,
    y_accepted: np.ndarray,
    x_rejected: np.ndarray,
    n_iterations: int = 3,
    n_bins: int = 8,
) -> dict[str, np.ndarray | float]:
    """Alternate a PD score, parcelled reject labels, and inverse-propensity weights."""
    x_accepted = np.asarray(x_accepted, dtype=float)
    y_accepted = np.asarray(y_accepted, dtype=int)
    x_rejected = np.asarray(x_rejected, dtype=float)
    p_accept, _, _ = approval_propensity(x_accepted, x_rejected)
    accept_weight = 1.0 / p_accept
    pd_model = LogisticRegression(C=1.0, solver="lbfgs", max_iter=500)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        pd_model.fit(x_accepted, y_accepted)
    soft = parcel_soft_labels(pd_model.predict_proba(x_accepted)[:, 1], y_accepted, pd_model.predict_proba(x_rejected)[:, 1], n_bins)
    for _ in range(n_iterations):
        # Two rows per reject implement the soft label: y=1 with weight q, y=0 with weight 1-q.
        x_soft = np.vstack([x_rejected, x_rejected])
        y_soft = np.concatenate([np.ones(len(x_rejected)), np.zeros(len(x_rejected))])
        w_soft = np.concatenate([soft, 1.0 - soft])
        design = np.vstack([x_accepted, x_soft])
        target = np.concatenate([y_accepted, y_soft])
        weight = np.concatenate([accept_weight, w_soft])
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            pd_model.fit(design, target, sample_weight=weight)
        accept_pd = pd_model.predict_proba(x_accepted)[:, 1]
        reject_pd = pd_model.predict_proba(x_rejected)[:, 1]
        soft = parcel_soft_labels(accept_pd, y_accepted, reject_pd, n_bins)
    accept_pd = pd_model.predict_proba(x_accepted)[:, 1]
    reject_pd = pd_model.predict_proba(x_rejected)[:, 1]
    return {
        "accept_weight": accept_weight,
        "accept_pd": accept_pd,
        "reject_pd": reject_pd,
        "reject_soft_label": soft,
        "accept_bad_rate": float(np.mean(y_accepted)),
        "through_the_door_pd": float(np.mean(np.concatenate([accept_pd, reject_pd]))),
        "booked_pd": float(np.mean(accept_pd)),
    }


def cutoff_for_bad_rate(pd_score: np.ndarray, outcome: np.ndarray, max_bad_rate: float) -> float:
    """Safest-first approval cutoff that keeps the expected bad rate at or under the budget.

    ``outcome`` may be a hard label or a soft parcelled probability.
    """
    pd_score = np.asarray(pd_score, dtype=float)
    outcome = np.asarray(outcome, dtype=float)
    order = np.argsort(pd_score)
    cumulative_bad = np.cumsum(outcome[order])
    count = np.arange(1, len(order) + 1)
    within = cumulative_bad / count <= max_bad_rate
    if not np.any(within):
        return float(pd_score[order[0]])
    last = int(np.max(np.where(within)))
    return float(pd_score[order[last]])
