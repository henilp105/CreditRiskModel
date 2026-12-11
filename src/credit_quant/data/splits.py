"""Chronological out-of-time splits and contractual-maturity filters."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

_RESOLVED_GOOD = {
    "fully paid",
    "does not meet the credit policy. status:fully paid",
}
_RESOLVED_BAD = {
    "charged off",
    "default",
    "does not meet the credit policy. status:charged off",
}


def parse_term_months(values: pd.Series) -> pd.Series:
    def _one(value: object) -> float:
        if value is None or (isinstance(value, float) and np.isnan(value)):
            return np.nan
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
        match = re.search(r"\d+", str(value))
        if match is None:
            return np.nan
        return float(match.group(0))

    return values.map(_one).astype(float)


def orderable_time(values: pd.Series) -> pd.Series:
    """Map an origination column to a monotonically comparable axis.

    Numeric cohort ids such as WEEK_NUM are kept as floats. Calendar strings
    such as Lending Club ``Dec-2018`` become month-start timestamps.
    """
    if pd.api.types.is_numeric_dtype(values):
        return values.astype(float)
    month_named = pd.to_datetime(values, format="%b-%Y", errors="coerce")
    if float(month_named.notna().mean()) >= 0.8:
        return month_named
    parsed = pd.to_datetime(values, errors="coerce")
    if float(parsed.notna().mean()) < 0.8:
        raise ValueError("time column is neither numeric nor parseable as dates")
    return parsed


def parse_cutoff(value: str | float | int, sample: pd.Series) -> pd.Timestamp | float:
    if pd.api.types.is_numeric_dtype(sample):
        return float(value)
    return pd.Timestamp(value)


def chronological_masks(
    time: pd.Series,
    train_end: str | float | int,
    oot_val_end: str | float | int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """In-time train, OOT validation, and locked OOT holdout.

    Boundaries are inclusive on the left-hand cohort and exclusive on the next:
    train is ``time <= train_end``, validation is ``train_end < time <= oot_val_end``,
    and holdout is ``time > oot_val_end``.
    """
    axis = orderable_time(time)
    train_cut = parse_cutoff(train_end, axis)
    val_cut = parse_cutoff(oot_val_end, axis)
    if not train_cut < val_cut:
        raise ValueError("train_end must be strictly earlier than oot_val_end")
    known = axis.notna().to_numpy()
    train = known & (axis <= train_cut).to_numpy()
    validation = known & (axis > train_cut).to_numpy() & (axis <= val_cut).to_numpy()
    holdout = known & (axis > val_cut).to_numpy()
    _assert_strict_order(axis, train, validation, holdout)
    return train, validation, holdout


def _assert_strict_order(
    axis: pd.Series,
    train: np.ndarray,
    validation: np.ndarray,
    holdout: np.ndarray,
) -> None:
    if not train.any() or not validation.any() or not holdout.any():
        raise ValueError("chronological split produced an empty train, validation, or holdout cohort")
    if bool(np.any(train & validation) or np.any(train & holdout) or np.any(validation & holdout)):
        raise ValueError("chronological cohorts overlap")
    if axis[train].max() >= axis[validation].min():
        raise ValueError("max(train time) must be strictly below min(OOT validation time)")
    if axis[validation].max() >= axis[holdout].min():
        raise ValueError("max(OOT validation time) must be strictly below min(holdout time)")


def seeded_masks(
    n_rows: int,
    train_fraction: float,
    val_fraction: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Locked row partition for tapes that have no origination date.

    This is a CI device for Give Me Some Credit. It is not an out-of-time vintage split.
    """
    if n_rows < 3:
        raise ValueError("need at least three rows to form train, validation, and holdout")
    permutation = np.random.default_rng(seed).permutation(n_rows)
    n_train = max(1, int(round(n_rows * train_fraction)))
    n_val = max(1, int(round(n_rows * val_fraction)))
    if n_train + n_val >= n_rows:
        n_val = max(1, n_rows - n_train - 1)
    train_idx = permutation[:n_train]
    val_idx = permutation[n_train : n_train + n_val]
    hold_idx = permutation[n_train + n_val :]
    train = np.zeros(n_rows, dtype=bool)
    validation = np.zeros(n_rows, dtype=bool)
    holdout = np.zeros(n_rows, dtype=bool)
    train[train_idx] = True
    validation[val_idx] = True
    holdout[hold_idx] = True
    return train, validation, holdout


def maturity_mask(issue: pd.Series, term_months: pd.Series, asof: str | pd.Timestamp) -> np.ndarray:
    """True when the contractual term is fully observable by ``asof``.

    Unmatured loans are excluded rather than labelled as non-defaults. A young
    current loan has not had time to default, so coding it as 0 pulls the
    realised default rate down.
    """
    opened = orderable_time(issue)
    term = parse_term_months(term_months)
    horizon = pd.Timestamp(asof)
    matured_at = opened + pd.to_timedelta(np.round(term * 30.4375), unit="D")
    return (matured_at <= horizon).fillna(False).to_numpy()


def resolved_default_flag(status: pd.Series) -> pd.Series:
    """Map Lending Club ``loan_status`` to 0, 1, or NA when the loan is unresolved."""

    def _one(value: object) -> float:
        label = str(value).strip().lower()
        if label in _RESOLVED_GOOD:
            return 0.0
        if label in _RESOLVED_BAD:
            return 1.0
        return np.nan

    return status.map(_one).astype(float)
