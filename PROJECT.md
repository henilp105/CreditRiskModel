# Credit Risk Assessment & Default Prediction Model

## Project Overview

This project implements a comprehensive credit risk assessment and loan default prediction system using advanced machine learning techniques. The model combines ensemble methods (XGBoost, Random Forest, Logistic Regression) with rigorous feature engineering and SHAP-based explainability to achieve high predictive accuracy while maintaining interpretability for business stakeholders.

### Key Objectives
- **Accurate Default Prediction**: Develop models with ROC-AUC > 0.75 for reliable default classification
- **Feature Engineering**: Implement Weight of Evidence (WoE) encoding and Information Value (IV) analysis
- **Model Explainability**: Use SHAP values to interpret individual predictions
- **Ensemble Methods**: Combine multiple algorithms for robust predictions
- **Production-Ready**: Well-documented, scalable code structure

---

## Mathematical Foundation

### 1. Feature Engineering

#### Weight of Evidence (WoE)
WoE measures the separation of events (defaults) from non-events (good credits):

```
WoE = ln(% Events / % Non-Events)
```

**Information Value (IV):**
```
IV = Σ (% Events - % Non-Events) × WoE
```

- **IV < 0.02**: Negligible predictive power
- **0.02 ≤ IV < 0.1**: Weak predictor
- **0.1 ≤ IV < 0.3**: Medium predictor
- **0.3 ≤ IV < 0.5**: Strong predictor
- **IV ≥ 0.5**: Exceptional predictor

### 2. Logistic Regression (Baseline)

**Model:**
```
P(Y=1|X) = 1 / (1 + e^(-z))
where z = β₀ + β₁X₁ + ... + βₙXₙ
```

**Loss Function (Binary Cross-Entropy):**
```
L = -[y·log(ŷ) + (1-y)·log(1-ŷ)]
```

Interpretation: Coefficients represent log-odds change for unit increase in feature.

### 3. Random Forest

**Algorithm:**
- Trains T decision trees on bootstrap samples
- Final prediction: `P(Y=1) = (1/T) × Σ P_t(Y=1)`
- Feature importance: Based on Gini impurity reduction

**Gini Impurity:**
```
Gini = 1 - Σ p_i²
```

### 4. XGBoost (Gradient Boosting)

**Objective Function:**
```
F(x) = Σ f_t(x)
where f_t minimizes: L(y, F_{t-1}(x) + f_t(x)) + Ω(f_t)
```

**Regularization:**
```
Ω(f) = γT + (1/2)λ||w||²
```

Where:
- γ: Complexity penalty for nodes
- λ: L2 regularization on weights
- T: Number of leaves

**Key Advantages:**
- Built-in regularization prevents overfitting
- Handles missing values automatically
- Efficient computation via gradient and Hessian

### 5. Ensemble Voting (Soft Voting)

```
P(Y=1) = (1/M) × Σ w_m × P_m(Y=1)
```

Combines predictions from multiple models with learned weights.

### 6. SHAP Values (Model Explainability)

**Theoretical Basis (Shapley Values):**
```
φᵢ = Σ |S|!(n-|S|-1)!/n! × [f(S∪{i}) - f(S)]
```

Where:
- S: Set of features
- f(S): Model prediction using features in S
- φᵢ: Contribution of feature i to prediction

**Interpretation:**
- Positive SHAP: Increases default probability
- Negative SHAP: Decreases default probability
- Magnitude: Strength of impact

---

## Data Pipeline

### Phase 1: Data Loading & Exploration
- Load German Credit dataset (1000 samples)
- Analyze class imbalance
- Identify missing values and outliers

### Phase 2: Preprocessing
- **Missing Value Imputation**: Mean/median strategy
- **Outlier Detection**: Z-score method (threshold=3)
- **Type Conversion**: Categorical encoding

### Phase 3: Feature Engineering
- **WoE Encoding**: Transform categorical features
- **Binning**: Discretize continuous variables
- **Feature Selection**: IV-based selection (IV > 0.1)
- **Scaling**: StandardScaler normalization

### Phase 4: Train-Test Split
- **Train: 60%** (stratified on target)
- **Validation: 20%** (hyperparameter tuning)
- **Test: 20%** (final evaluation)

---

## Model Architecture

### Baseline: Logistic Regression
- **Parameters**: max_iter=1000, solver='lbfgs'
- **Purpose**: Linear baseline for comparison
- **Interpretability**: Direct coefficient interpretation

### Ensemble 1: Random Forest
- **Parameters**: n_estimators=100, max_depth=auto
- **Advantage**: Handles non-linearity, feature interactions
- **Feature Importance**: Gini-based

### Ensemble 2: XGBoost (Primary)
- **Parameters**:
  - max_depth: 6
  - learning_rate: 0.1
  - subsample: 0.8 (row subsampling)
  - colsample_bytree: 0.8 (column subsampling)
  - lambda: 1.0 (L2 regularization)
  - alpha: 0.5 (L1 regularization)
- **Early Stopping**: 10 rounds on validation AUC

### Ensemble 3: Gradient Boosting
- **Parameters**: n_estimators=100, learning_rate=0.1

### Final: Voting Ensemble
- **Strategy**: Soft voting with weights [1, 1, 2]
- **Weights**: Higher weight for XGBoost (best individual performance)

---

## Evaluation Metrics

### Classification Metrics
- **ROC-AUC**: Threshold-independent measure (primary metric)
- **Accuracy**: Overall correctness
- **Precision**: Of predicted defaults, how many are actual?
- **Recall**: Of actual defaults, how many detected?
- **F1-Score**: Harmonic mean of precision & recall

### Business Metrics
- **Type I Error (False Positive)**: Incorrectly flag good customer → Lost revenue
- **Type II Error (False Negative)**: Miss actual default → Financial loss
- **Lift**: How much better than random baseline

---

## Results & Interpretation

### Expected Model Performance
- **XGBoost ROC-AUC**: ~0.75-0.80
- **Ensemble ROC-AUC**: ~0.77-0.82 (superior generalization)

### Feature Importance (Top 5 Expected)
1. **Credit Amount**: Larger loans → Higher default risk
2. **Employment Duration**: Stable employment → Lower risk
3. **Age**: Life stage impacts creditworthiness
4. **Duration**: Loan term affects repayment ability
5. **Credit History**: Past behavior predicts future

### SHAP Interpretation Example
- A 35-year-old with $5000 credit has -0.15 SHAP (protective)
- Credit amount >$10000 adds +0.08 SHAP (risk)
- Net prediction = base + sum of SHAP values

---

## Installation & Usage

### Requirements
- Python 3.8+
- Required packages: numpy, pandas, scikit-learn, xgboost, shap, matplotlib

### Setup
```bash
pip install -r requirements.txt
```

### Execution
```bash
python train.py
```

### Output
- `models/model_comparison.csv`: Performance metrics
- `models/feature_importance.csv`: Feature rankings
- `models/shap_feature_importance.csv`: SHAP-based importance
- `models/*.png`: Visualizations

---

## Technical Rigor & Best Practices

✓ **Cross-Validation**: Stratified K-fold (5 folds)  
✓ **Hyperparameter Tuning**: Early stopping, regularization  
✓ **Class Imbalance Handling**: Stratified split, class_weight='balanced'  
✓ **Feature Scaling**: StandardScaler (important for LR, RF)  
✓ **Reproducibility**: Fixed random_state=42 throughout  
✓ **Model Explainability**: SHAP + feature importance  
✓ **Validation Strategy**: Separate validation set for hyperparameter selection  

---

## Business Application

### Loan Approval Workflow
1. Collect applicant features
2. Preprocess using fitted scalers/encoders
3. Run through ensemble model → default probability
4. If probability < 25%: Approve
5. If probability 25-50%: Manual review (use SHAP)
6. If probability > 50%: Decline

### SHAP in Review
- Show top 3 factors pushing toward/away from default
- Provide context (average vs. this customer)
- Enable fair, explainable decisions

---

## Conclusion

This project demonstrates a production-grade credit risk model combining:
- **Rigor**: Mathematical foundations in feature engineering & ensemble methods
- **Performance**: Multiple validation strategies ensure generalization
- **Interpretability**: SHAP values enable explainable AI
- **Scalability**: Modular code for real-world deployment

The ensemble approach leverages strengths of multiple algorithms while SHAP explainability ensures stakeholder trust and regulatory compliance.
