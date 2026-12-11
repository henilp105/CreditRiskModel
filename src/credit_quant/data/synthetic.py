"""Small offline tapes that follow the real schemas. They are not Kaggle extracts."""

from __future__ import annotations

import numpy as np
import pandas as pd


def make_gmsc(n_rows: int = 2000, seed: int = 7) -> pd.DataFrame:
    """Give Me Some Credit column layout, including 96/98 sentinels and missing income."""
    rng = np.random.default_rng(seed)
    util = np.clip(rng.beta(2.0, 3.0, n_rows) * 1.5, 0, 2.5)
    age = rng.integers(21, 80, n_rows)
    severity = rng.choice([0, 1, 2, 3, 4], n_rows, p=[0.72, 0.12, 0.08, 0.05, 0.03])
    sentinel = rng.random(n_rows) < 0.06
    sentinel_code = rng.choice([96.0, 98.0], n_rows)

    def _delinquency(scale: float) -> np.ndarray:
        counts = np.clip(np.round(severity * scale), 0, 6).astype(float)
        counts[sentinel] = sentinel_code[sentinel]
        return counts

    income = rng.lognormal(8.35, 0.35, n_rows)
    income_missing = rng.random(n_rows) < 0.20
    income[income_missing] = np.nan
    ordinary_debt = np.clip(rng.lognormal(-0.4, 0.45, n_rows), 0, 4)
    extreme_debt = rng.uniform(20, 400, n_rows)
    debt = np.where(income_missing, extreme_debt, ordinary_debt)
    dependents = rng.choice([0, 1, 2, 3, 4], n_rows, p=[0.4, 0.25, 0.2, 0.1, 0.05]).astype(float)
    dependents[rng.random(n_rows) < 0.03] = np.nan
    open_lines = rng.integers(0, 20, n_rows)
    real_estate = rng.integers(0, 5, n_rows)

    income_for_signal = np.where(np.isnan(income), 4000.0, income)
    dependents_for_signal = np.where(np.isnan(dependents), 0.0, dependents)
    logit = (
        -3.15
        + 2.1 * util
        + 0.38 * severity
        + 0.45 * np.log1p(np.clip(debt, 0, 8))
        - 0.018 * (age - 45)
        - 0.22 * (np.log(income_for_signal) - 8.35)
        + 0.08 * dependents_for_signal
    )
    probability = 1.0 / (1.0 + np.exp(-logit))
    target = rng.binomial(1, np.clip(probability, 0.01, 0.85))
    return pd.DataFrame(
        {
            "SeriousDlqin2yrs": target.astype(int),
            "RevolvingUtilizationOfUnsecuredLines": util,
            "age": age.astype(int),
            "NumberOfTime30-59DaysPastDueNotWorse": _delinquency(1.0),
            "DebtRatio": debt,
            "MonthlyIncome": income,
            "NumberOfOpenCreditLinesAndLoans": open_lines.astype(int),
            "NumberOfTimes90DaysLate": _delinquency(0.7),
            "NumberRealEstateLoansOrLines": real_estate.astype(int),
            "NumberOfTime60-89DaysPastDueNotWorse": _delinquency(0.5),
            "NumberOfDependents": dependents,
        }
    )


def make_lending_club_like(n_rows: int = 1500, seed: int = 11, asof: str = "2023-12-31") -> pd.DataFrame:
    """Origination fields plus the quarantined cash-flow columns and a status flag."""
    rng = np.random.default_rng(seed)
    issue = pd.Series(
        pd.to_datetime(rng.choice(pd.date_range("2012-01-01", "2018-06-01", freq="MS"), n_rows))
    )
    term = rng.choice([36, 60], n_rows, p=[0.7, 0.3])
    loan_amnt = rng.integers(1000, 35000, n_rows)
    annual_inc = rng.lognormal(10.8, 0.4, n_rows)
    dti = np.clip(rng.lognormal(2.6, 0.35, n_rows), 1, 45)
    revol_util = np.clip(rng.normal(45, 22, n_rows), 0, 120)
    fico = np.clip(rng.normal(700, 35, n_rows), 620, 820)
    grade = np.array(list("ABCDEFG"))[np.digitize(dti, [8, 12, 16, 20, 26, 32])]
    matured = issue + pd.to_timedelta(np.round(term * 30.4375), unit="D") <= pd.Timestamp(asof)
    logit = -2.4 + 0.045 * (dti - 15) + 0.012 * (revol_util - 40) - 0.01 * (fico - 700)
    default_p = 1.0 / (1.0 + np.exp(-logit))
    defaulted = rng.random(n_rows) < default_p
    status = np.full(n_rows, "Current", dtype=object)
    status[matured & ~defaulted] = "Fully Paid"
    status[matured & defaulted] = "Charged Off"
    # A slice of young charge-offs: resolved economically, but the term has not elapsed.
    young = ~matured & (rng.random(n_rows) < 0.04)
    status[young] = "Charged Off"
    paid_fraction = np.where(status == "Fully Paid", 1.0, np.where(status == "Charged Off", 0.35, 0.2))
    return pd.DataFrame(
        {
            "loan_amnt": loan_amnt.astype(float),
            "term": [f" {t} months" for t in term],
            "int_rate": np.clip(8 + dti * 0.25 + rng.normal(0, 0.4, n_rows), 5, 28),
            "annual_inc": annual_inc,
            "dti": dti,
            "revol_util": revol_util,
            "delinq_2yrs": rng.choice([0, 1, 2, 3], n_rows, p=[0.8, 0.12, 0.06, 0.02]),
            "inq_last_6mths": rng.integers(0, 6, n_rows),
            "fico_range_low": fico,
            "grade": grade,
            "issue_d": issue.dt.strftime("%b-%Y"),
            "loan_status": status,
            "total_pymnt": loan_amnt * paid_fraction,
            "total_rec_prncp": loan_amnt * paid_fraction * 0.8,
            "total_rec_int": loan_amnt * paid_fraction * 0.18,
            "total_rec_late_fee": np.where(defaulted, rng.uniform(0, 40, n_rows), 0.0),
            "recoveries": np.where(defaulted & matured, loan_amnt * 0.08, 0.0),
            "out_prncp": np.where(status == "Current", loan_amnt * 0.7, 0.0),
            "last_pymnt_amnt": loan_amnt * 0.03,
        }
    )
