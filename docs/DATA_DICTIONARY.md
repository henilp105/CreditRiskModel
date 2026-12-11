# Data dictionary

Column roles for the tapes this package knows how to train on. Raw files belong in `data/raw/` and are gitignored.

## Give Me Some Credit

Target `SeriousDlqin2yrs`: 90 or more days past due within two years of observation. There is no origination timestamp, so `configs/ci_gmsc.yaml` uses a seeded partition and the report must not be described as an out-of-time vintage test.

| Column | Role |
| --- | --- |
| RevolvingUtilizationOfUnsecuredLines | Origination predictor. Monotone +1 (higher utilization, higher PD). |
| age | Origination predictor. Monotone −1. |
| NumberOfTime30-59DaysPastDueNotWorse | Origination predictor. Codes 96 and 98 are sentinels, not counts. Monotone +1 on the real counts. |
| DebtRatio | Origination predictor. Extreme values often accompany missing income. Monotone +1. |
| MonthlyIncome | Origination predictor. Missingness is kept as `MonthlyIncome_missing` because it is informative. Monotone −1. |
| NumberOfOpenCreditLinesAndLoans | Origination predictor. Unconstrained. |
| NumberOfTimes90DaysLate | Same sentinel treatment as the 30–59 count. Monotone +1. |
| NumberRealEstateLoansOrLines | Origination predictor. Unconstrained. |
| NumberOfTime60-89DaysPastDueNotWorse | Same sentinel treatment. Monotone +1. |
| NumberOfDependents | Missingness kept as its own flag. Monotone +1. |

## Lending Club accepted tape

`issue_d` is the cohort key (parsed from `Mon-YYYY`). `term` is contractual maturity. `loan_status` becomes the target and is not a feature.

Resolved good: `Fully Paid`, and the "does not meet the credit policy" fully-paid variant.

Resolved bad: `Charged Off`, `Default`, and the policy charged-off variant.

`Current`, grace, and late statuses are unresolved and are dropped. A loan is also dropped until `issue_d + term` is on or before `asof`, so a young current loan is never labelled 0.

PD allowlist in `configs/lending_club.yaml`: `loan_amnt`, `int_rate`, `annual_inc`, `dti`, `revol_util`, `delinq_2yrs`, `inq_last_6mths`, `fico_range_low`, `grade` (ordered A–G).

Quarantined from that matrix, kept for LGD/EAD: `total_pymnt`, `total_rec_prncp`, `total_rec_int`, `total_rec_late_fee`, `recoveries`, `out_prncp`, `last_pymnt_amnt`, plus the later servicing, hardship, and settlement fields listed in `credit_quant.data.ingest.LENDING_CLUB_QUARANTINE`.

The accepted-file gate is the uncompressed CSV: SHA-256 `3eae03c28fd9d2e8a076ebeb73507e8d4d0f44d90500decdb0936e0933d1f36a`, 2,260,701 data rows, 151 columns, 1,675,133,810 bytes.

Rejected applications are used only by `credit_quant.models.reject_inference` on the overlapping application columns.

## Home Credit Model Stability

`WEEK_NUM` orders the cohorts and is not a PD feature. `configs/home_credit_stability.yaml` leaves a placeholder allowlist on purpose: replace it with decision-time depth=0 columns and with aggregates built by `aggregate_panel` (`case_id`, `num_group1` / `num_group2` rolled to mean, max, sum, and count). Suffix letters in that schema (P, M, A, D, T, L) are source encodings, not economic names.

## FRED

Joined to the lagged origination month: unemployment (`UNRATE`), federal funds (`FEDFUNDS`), CPI (`CPIAUCSL`), the 10-year yield (`DGS10`), and the Baa spread (`BAA10Y`).

## German Credit (legacy only)

Space-separated, 1,000 rows, 20 predictors, status `1` good (700) and `2` bad (300). Documented in `data/legacy/german_credit.doc`. No pipeline config reads it.
