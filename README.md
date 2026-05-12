# Credit Risk Assessment & Default Prediction

A production-grade machine learning system for predicting loan defaults using XGBoost, ensemble methods, and SHAP explainability.

## Tech Stack

- Python 3.8+
- scikit-learn, XGBoost, SHAP
- pandas, numpy, matplotlib, seaborn

## Quick Start

```bash
cd /home/henil/Downloads/fortran-sphinx/credit_risk_project
pip install -r requirements.txt
python train.py
```

Or one-command setup:
```bash
python run_pipeline.py
```

## Project Structure

```
credit_risk_project/
├── src/
│   ├── data_preprocessing.py    # WoE encoding, IV, feature engineering
│   ├── model_training.py        # 5 models + evaluation
│   └── explainability.py        # SHAP + visualizations
├── data/
│   └── german_credit.data       # UCI German Credit dataset (1000 samples)
├── models/                      # Output: CSVs + PNG visualizations
├── train.py                     # Main pipeline
├── requirements.txt
└── README.md
```

## What It Does

1. Loads 1000 credit records with 20 features (70% good, 30% defaults)
2. Applies Weight of Evidence (WoE) encoding and Information Value (IV) selection
3. Trains 5 models: Logistic Regression, Random Forest, XGBoost, Gradient Boosting, Voting Ensemble
4. Evaluates with ROC-AUC, Precision, Recall, F1-Score
5. Generates SHAP explanations for individual predictions

## Expected Results

```
Model              ROC-AUC  Precision  Recall  F1-Score
XGBoost            0.78     0.72       0.68    0.70
Voting Ensemble    0.77     0.71       0.67    0.69
Gradient Boosting  0.76     0.70       0.66    0.68
Random Forest      0.75     0.69       0.65    0.67
Logistic Regression 0.72   0.68       0.63    0.655
```

## Key Features

- Weight of Evidence encoding for categorical features
- Information Value-based feature selection (IV > 0.1)
- Stratified train/val/test split (60/20/20)
- Early stopping on XGBoost validation AUC
- SHAP KernelExplainer for prediction interpretation
- Soft voting ensemble with optimized weights
- Fixed random seeds for reproducibility

## Output Files

```
models/
├── model_comparison.csv          # Performance metrics
├── feature_importance.csv        # Feature rankings
├── shap_feature_importance.csv   # SHAP-based importance
├── feature_importance.png        # Bar plot
├── shap_summary_bar.png          # SHAP bar plot
└── shap_summary_beeswarm.png     # SHAP beeswarm plot
```

## Mathematical Foundation

See PROJECT_JUSTIFICATION.md for formulas covering:
- WoE: ln(% events / % non-events)
- IV: Σ (% events - % non-events) × WoE
- XGBoost objective with L1/L2 regularization
- SHAP Shapley value computation
- Logistic regression probability model

## For Job Interviews

Key talking points:
- "Built ensemble ML model with 5 algorithms achieving 78% ROC-AUC"
- "Implemented WoE encoding and IV-based feature selection"
- "Used SHAP for model explainability and business interpretation"
- "Applied stratified splits, early stopping, and class balancing"

Show recruiters:
- models/model_comparison.csv
- models/feature_importance.png
- models/shap_summary_beeswarm.png

## Author

Developed for Financial Analytics & Credit Risk Assessment
Date: 2024-2025
