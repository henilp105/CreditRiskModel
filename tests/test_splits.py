import numpy as np
import pandas as pd

from credit_quant.data.splits import chronological_masks, maturity_mask, resolved_default_flag, seeded_masks


def test_chronological_split_is_strictly_ordered():
    issue = pd.Series(pd.date_range("2014-01-01", periods=36, freq="MS").strftime("%b-%Y").tolist() * 4)
    train, validation, holdout = chronological_masks(issue, "2015-12-31", "2016-06-30")
    axis = pd.to_datetime(issue, format="%b-%Y")
    assert axis[train].max() < axis[validation].min()
    assert axis[validation].max() < axis[holdout].min()
    assert not np.any(train & validation)


def test_week_num_split_uses_numeric_order():
    week = pd.Series(np.repeat(np.arange(0, 100), 3))
    train, validation, holdout = chronological_masks(week, 70, 91)
    assert week[train].max() < week[validation].min()
    assert week[validation].max() < week[holdout].min()


def test_unmatured_loans_are_excluded_and_would_have_lowered_the_default_rate():
    issue = pd.Series(["Jan-2016", "Jan-2016", "Jan-2018", "Jan-2018"])
    term = pd.Series([" 36 months", " 36 months", " 36 months", " 36 months"])
    seasoned = maturity_mask(issue, term, "2019-06-30")
    assert seasoned.tolist() == [True, True, False, False]
    status = pd.Series(["Fully Paid", "Charged Off", "Current", "Current"])
    resolved = resolved_default_flag(status)
    realised = resolved[seasoned].mean()
    # Coding the two unmatured current loans as non-default cuts the bad rate in half.
    biased = np.array([0.0, 1.0, 0.0, 0.0]).mean()
    assert realised == 0.5
    assert biased < realised


def test_seeded_partitions_do_not_overlap():
    train, validation, holdout = seeded_masks(100, 0.6, 0.2, seed=1)
    assert train.sum() + validation.sum() + holdout.sum() == 100
    assert not np.any(train & validation)
    assert not np.any(holdout & train)
