# Credit quant

Research platform for origination PD: leakage controls, monotone scorecards, constrained gradient boosting, out-of-time calibration, Basel III IRB capital, and IFRS 9 lifetime ECL.

Run it with conda base:

```bash
conda run -n base python -m pip install -e ".[dev]"
conda run -n base credit-quant train --config configs/ci_gmsc.yaml --demo
conda run -n base pytest
```

`--demo` builds a synthetic Give Me Some Credit schema (sentinels 96/98, missing income) so the package runs without a multi-gigabyte download. It is not a Kaggle score.

## Layout

```
configs/                  experiment YAML (splits, allowlists, quarantine, monotone signs)
src/credit_quant/         installable package
  data/                   lazy Polars scans, DuckDB shape checks, OOT and maturity splits
  features/               optbinning WoE, FRED joins, depth-table aggregation
  models/                 scorecard points, LightGBM/XGBoost, calibration, reject inference
  risk/                   CRE31 Vasicek capital, IFRS 9 staged ECL
  validation/             Gini, KS, Brier, ECE, PSI, CSI, gini_stability, rank order
  cli.py                  credit-quant train
scripts/fetch_data.py     Kaggle CLI + Lending Club SHA-256 gate + FRED CSV pull
tests/                    leakage, bin invariants, Basel identities, GMSC smoke test
docs/MODEL_CARD.md        SR 11-7 card, including the audit of the retired scripts
data/legacy/              retired German Credit file (not used for training)
```

`data/raw/` and `data/processed/` are gitignored.

## Reproduce a tape

Lending Club, then verify the uncompressed accepted file before any training:

```bash
conda run -n base python scripts/fetch_data.py --dataset lending_club --dest data/raw
conda run -n base python scripts/fetch_data.py --dataset lending_club --verify data/raw/lending_club/accepted_2007_to_2018Q4.csv
conda run -n base python scripts/fetch_data.py --dataset fred --dest data/raw
conda run -n base credit-quant train --config configs/lending_club.yaml --data data/raw/lending_club/accepted_2007_to_2018Q4.csv
```

The gate is SHA-256 `3eae03c28fd9d2e8a076ebeb73507e8d4d0f44d90500decdb0936e0933d1f36a`, 2,260,701 rows, 151 columns, 1,675,133,810 bytes. Give Me Some Credit and Home Credit Model Stability are the other `--dataset` choices. Kaggle credentials stay in `~/.kaggle/kaggle.json`.

Cohorts in `configs/lending_club.yaml`: in-time through 2015-12-31, OOT validation through 2017-06-30, holdout after that. Loans that are not both contractually mature by 2023-12-31 and resolved (`Fully Paid` / `Charged Off` / `Default`) never enter the fit. Post-origination cash fields are quarantined from the PD matrix.

## What the report contains

`artifacts/validation_report.json` has, for the scorecard, monotonic LightGBM, unconstrained LightGBM, and monotonic XGBoost:

- holdout Gini, KS, PR-AUC, recall at 1% FPR
- Brier, ECE, Hosmer–Lemeshow on sample-calibrated probabilities
- PSI, CSI, rank-order breaks, and (on chronological runs) `gini_stability`
- mean capital `K` and sum of RWA, with `legacy_106_applied: false`
- 12-month ECL and scenario-weighted lifetime ECL
- scorecard adverse-action reason codes

Cite those fields after a run. This README does not embed a leaderboard.

## Capital and ECL

Worst-case default rate at the 99.9% Vasicek shock, correlation `rho` from CRE31:

```
WCDR = Phi( (Phi^{-1}(PD) + sqrt(rho) Phi^{-1}(0.999)) / sqrt(1 - rho) )
K = LGD * (WCDR - PD) * MA
RWA = K * 12.5 * EAD
```

Wholesale `MA = (1 + (M - 2.5) b) / (1 - 1.5 b)` with `b = (0.11852 - 0.05478 ln PD)^2`. Retail `MA = 1`. Input floors: PD 5 bp; LGD 25% corporate unsecured, 5% residential mortgage, 50% QRRE, 30% other retail. The 72.5% output floor is `output_floor_rwa` against standardised RWA, not a factor inside `K`.

Point-in-time hazard, with `Z > 0` a benign cycle:

```
PD_PIT(t) = Phi( (Phi^{-1}(PD_TTC) - sqrt(rho) Z(t)) / sqrt(1 - rho) )
ECL = sum_s w_s * sum_t m_s(t) * LGD * EAD * (1 + EIR)^{-t}
```

`m_s(t)` is the unconditional marginal (hazard times survival). Weights multiply the scenario ECL after that sum. Stage 2 starts at 30 days past due or at a PD at least 3× origination PD. Stage 3 starts at 90 days past due or on a credit-impaired flag.

When a sample keeps only a fraction `r` of negatives, `logit(p_true) = logit(p_sample) + ln(r)`. For the Amex 5% negative subsample, `r = 0.05` and a sample probability of 1/2 becomes `0.05/1.05`.

## Binning

On in-time rows only, for bin `i`:

```
WoE_i = ln( (n_NE,i / n_NE) / (n_E,i / n_E) )
IV = sum (p_i - q_i) ln(p_i / q_i)
```

Regular bins have at least a 5% share, both classes present, and a monotone event rate. Missing values and sentinel codes are their own bins. Points use PDO 20 and a 600 score at 50:1 odds. Higher score is safer.

## Retired German Credit path

The old root scripts (`train.py`, `run_pipeline.py`, `requirements.txt`, and the loose `src/*.py` modules) are gone. `data/legacy/german_credit.data` is the 1973–1975 UCI file: 1,000 rows, 20 predictors, 700 good and 300 bad, no time axis. `tests/test_legacy_audit.py` locks that description. Training configs do not read it. The audit notes in `docs/MODEL_CARD.md` record the pre-split scaling and the target column that WoE could not see.
