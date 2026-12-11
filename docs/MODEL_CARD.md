# Model card

SR 11-7 style card for the `credit_quant` research platform. Numbers in a validation report come from `credit-quant train`. This card does not publish a fitted production score.

## Purpose

Rank and probability-score retail credit applications at origination, then translate calibrated PDs into finalized Basel III IRB risk-weighted assets and IFRS 9 scenario-weighted expected credit loss. The platform is a research and model-validation codebase, not a booking system.

## Data lineage

| Tape | Role | What is stored in git |
| --- | --- | --- |
| Give Me Some Credit | Fast CI fixture. 150,000 rows, 10 predictors, `SeriousDlqin2yrs`. No calendar. | Not stored. `configs/ci_gmsc.yaml` and `make_gmsc` reproduce the schema, including 96/98 delinquency sentinels and missing `MonthlyIncome`. |
| Lending Club accepted 2007–2018Q4 | Primary out-of-time tape. 2,260,701 rows, 151 columns, CC0. | Not stored. `scripts/fetch_data.py` checks SHA-256 `3eae03c28fd9d2e8a076ebeb73507e8d4d0f44d90500decdb0936e0933d1f36a`, 1,675,133,810 bytes, and shape 2,260,701 × 151 on the uncompressed CSV. |
| Lending Club rejected | Reject inference on the shared application fields. | Not stored. |
| Home Credit Model Stability | Alternative stability tape. Sequential `WEEK_NUM`, depth 0/1/2 histories. | Not stored. Aggregated with DuckDB on `case_id`. |
| German Credit (UCI) | Retired. 1,000 rows, 20 predictors, 700 good / 300 bad, no origination date, 1973–1975. | Archived at `data/legacy/` and excluded from training. |

FRED series joined on origination month, lagged one month: `UNRATE`, `FEDFUNDS`, `CPIAUCSL`, `DGS10`, `BAA10Y`.

### Leakage boundary

The PD matrix is an allowlist. Lending Club payment and recovery fields (`total_pymnt`, `total_rec_prncp`, `total_rec_int`, `total_rec_late_fee`, `recoveries`, `out_prncp`, `last_pymnt_amnt`, and the servicing dates and settlement fields in `LENDING_CLUB_QUARANTINE`) raise `LeakageError` if they are selected as PD features. They stay available for a separate LGD/EAD study.

Loans that have not reached contractual maturity, and loans whose `loan_status` is still unresolved, are dropped. They are not coded as non-defaults.

In-time rows are the only rows used to fit bin edges, WoE, winsor caps, and the classifiers. Platt and isotonic calibrators fit on the out-of-time validation window. The holdout is reserved for the report.

### What the previous scripts did wrong

Local inspection of the retired entry points:

- `train.py` called WoE encoding and `StandardScaler.fit` on the full German Credit frame, then called `train_test_split`. Validation moments were already in the fit.
- That WoE call ran after `Default` had been dropped, so the target was not in the frame. The information-value loop swallowed the resulting exceptions.
- The old WoE definition was `ln(% events / % non-events)`. This package uses non-events over events, which is the sign that makes a positive WoE a safer bin.
- `train.py` inserted `src` on `sys.path` because the tree was not an installable package.
- `RandomForestClassifier(class_weight="balanced")` changed probabilities with no Bayes prior-odds correction.
- Reported metrics were accuracy, precision, recall, F1, and ROC-AUC on a random stratified split. The README's 0.78 AUC table was an expected-results sketch, not a measured out-of-time result.
- SHAP used `KernelExplainer` around training rows, and the summary plots indexed `X_train` even when the values came from another slice.

## Methodology

1. **Scorecard.** Optbinning (constraint programming) proposes monotone cuts, with a pool-adjacent merge enforcing a 5% regular-bin floor, no zero event or non-event counts, and separate missing and sentinel bins. Logistic regression on the WoE matrix converts to points with PDO 20, base score 600, base odds 50:1. Adverse-action codes are the largest positive contributions to default log-odds.
2. **Gradient boosting.** LightGBM with economic `monotone_constraints`, an unconstrained LightGBM comparator, and monotonic XGBoost. Early stopping watches validation AUC. TreeSHAP, when requested, is computed on holdout rows.
3. **Calibration.** The validation-set calibrator with the lower Brier score (Platt or isotonic) is applied to the holdout. If negatives were sampled at rate `r < 1`, population log-odds move by `ln(r)` after calibration. Discrimination metrics stay on the sample probabilities, because the labels live in the sample.
4. **Reject inference.** Parceling plus iterative inverse-propensity weighting on accepted versus rejected applications.
5. **Capital and provisions.** See the equations in the README. Retail maturity adjustment is 1. The legacy 1.06 IRB scalar is not applied. IFRS 9 scenario weights multiply ECL after the discounted lifetime sum.

## Validation

Every `credit-quant train` report contains, per model:

- Discrimination: ROC-AUC, Gini, KS, PR-AUC, recall at 1% FPR.
- Calibration: Brier, ECE, Hosmer–Lemeshow, and vintage central tendency when a time key exists.
- Stability: PSI on scores, CSI on features, and `gini_stability` (slope, `falling_rate = min(0, slope)`, residual standard deviation) on chronological runs.
- Rank order: realised bad rate by score grade, with reversals counted.

Monitoring policy, not a statutory threshold:

- PSI or CSI above 0.25 raises an alert.
- An out-of-time Gini more than 10% below the in-sample development Gini raises an alert. The development Gini is in-sample and optimistic; the alert is a backstop, not a performance claim.

`gini_stability` does not apply the Home Credit leaderboard's unpublished scalar weights. The report stores the three components and an unweighted composite.

## Limitations

Vasicek ASRF, as implemented:

1. One systematic factor, so sector concentration is invisible.
2. Infinite granularity, so idiosyncratic risk is assumed to diversify away.
3. Gaussian tails with zero tail dependence.
4. Deterministic LGD, so downturn wrong-way risk is omitted.

Other limits:

- Give Me Some Credit has no origination date. Its seeded split is a regression fixture, not a vintage backtest.
- A one-month FRED lag is a publication convention, not a claim about each series' actual release calendar.
- Stage 2 PD-multiple of 3× is a policy parameter. The 30-days-past-due and 90-days-past-due rules are the standard presumptions.
- Reject inference cannot recover the true label of a declined applicant. It shows how the cut-off moves under an explicit selection model.
- No fair-lending data is on these tapes beyond what the source schema already contains. Subgroup parity is not estimated here.
- The German Credit archive remains only so the retirement check can confirm 1,000 rows and a 700/300 split.

## Change and use

Refit only through `credit-quant train --config ...`. Do not call `fit` on a frame that still contains quarantined columns or unmatured loans. Holdout metrics in `artifacts/validation_report.json` are the ones to cite.
