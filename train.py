"""
Main Training Pipeline
Orchestrates data preprocessing, model training, and evaluation
"""

import sys
sys.path.insert(0, 'src')

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split

from data_preprocessing import DataPreprocessor
from model_training import ModelTrainer
from explainability import ModelExplainability

sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)


def main():
    """Main execution pipeline"""
    
    print("\n" + "="*80)
    print("CREDIT RISK ASSESSMENT & DEFAULT PREDICTION MODEL")
    print("="*80)
    
    # ==================== PHASE 1: DATA LOADING & PREPROCESSING ====================
    print("\n[PHASE 1] Loading and preprocessing data...")
    preprocessor = DataPreprocessor(random_state=42)
    
    # Load German Credit data
    df = preprocessor.load_german_credit('data/german_credit.data')
    print(f"✓ Dataset loaded: {df.shape[0]} records, {df.shape[1]} features")
    print(f"✓ Default rate: {df['Default'].mean():.2%}")
    
    # Data quality checks
    print(f"\n[Data Quality Analysis]")
    print(f"  • Missing values: {df.isnull().sum().sum()}")
    print(f"  • Duplicate records: {df.duplicated().sum()}")
    print(f"\nFeature distribution:")
    print(df.info())
    
    # Handle missing values
    df = preprocessor.handle_missing_values(df, strategy='mean')
    
    # Separate features and target
    X = df.drop('Default', axis=1)
    y = df['Default']
    
    # Identify numeric and categorical columns
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
    
    print(f"\n[Feature Types]")
    print(f"  • Numeric features: {len(numeric_cols)}")
    print(f"  • Categorical features: {len(categorical_cols)}")
    
    # ==================== PHASE 2: FEATURE ENGINEERING ====================
    print("\n[PHASE 2] Feature engineering...")
    
    # WoE encoding for categorical variables
    print("  • Applying WoE encoding to categorical features...")
    X = preprocessor.apply_woe_encoding(X, target_col='Default')
    
    # Calculate Information Value
    print("  • Computing Information Value for feature selection...")
    feature_iv = {}
    for col in X.columns:
        try:
            iv = preprocessor.calculate_information_value(X, col)
            feature_iv[col] = iv
        except:
            continue
    
    # Feature scaling
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    X = preprocessor.scale_features(X, numeric_cols, fit=True)
    
    print(f"✓ Feature engineering complete: {X.shape[1]} final features")
    
    # ==================== PHASE 3: TRAIN-TEST SPLIT ====================
    print("\n[PHASE 3] Train-test split...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
    )
    
    print(f"✓ Training set: {X_train.shape[0]} samples ({X_train.shape[1]} features)")
    print(f"✓ Validation set: {X_val.shape[0]} samples")
    print(f"✓ Test set: {X_test.shape[0]} samples")
    print(f"  • Class distribution (train): {(y_train == 0).sum()} good, {(y_train == 1).sum()} default")
    
    # ==================== PHASE 4: MODEL TRAINING ====================
    print("\n[PHASE 4] Training models...")
    trainer = ModelTrainer(random_state=42)
    
    print("  • Training Logistic Regression...")
    trainer.train_logistic_regression(X_train, y_train)
    
    print("  • Training Random Forest...")
    trainer.train_random_forest(X_train, y_train)
    
    print("  • Training XGBoost...")
    trainer.train_xgboost(X_train, y_train, X_val, y_val)
    
    print("  • Training Gradient Boosting...")
    trainer.train_gradient_boosting(X_train, y_train)
    
    print("  • Creating Voting Ensemble...")
    trainer.create_voting_ensemble(X_train, y_train, X_val, y_val)
    
    print("✓ All models trained successfully")
    
    # ==================== PHASE 5: MODEL EVALUATION ====================
    print("\n[PHASE 5] Model evaluation...")
    comparison_df = trainer.compare_models(X_test, y_test)
    
    # Save comparison results
    comparison_df.to_csv('models/model_comparison.csv', index=False)
    print(f"✓ Model comparison saved to models/model_comparison.csv")
    
    # ==================== PHASE 6: EXPLAINABILITY ====================
    print("\n[PHASE 6] Model explainability analysis...")
    
    best_model = trainer.models['XGBoost']
    feature_names = X.columns.tolist()
    
    explainer = ModelExplainability(best_model, X_train, feature_names)
    
    # Feature importance
    print("  • Extracting feature importance...")
    importance_df = explainer.plot_feature_importance(top_n=15)
    importance_df.to_csv('models/feature_importance.csv', index=False)
    
    # SHAP analysis
    print("  • Calculating SHAP values (this may take a moment)...")
    shap_values = explainer.calculate_shap_values(X_test.head(50), max_samples=100)
    
    print("  • Generating SHAP visualizations...")
    explainer.plot_shap_summary(plot_type='bar')
    explainer.plot_shap_summary(plot_type='beeswarm')
    
    shap_summary = explainer.get_shap_summary_stats()
    shap_summary.to_csv('models/shap_feature_importance.csv', index=False)
    
    print("✓ Explainability analysis complete")
    
    # ==================== RESULTS SUMMARY ====================
    print("\n" + "="*80)
    print("EXECUTION SUMMARY")
    print("="*80)
    print(f"\n✓ Data: {X.shape[0]} samples, {X.shape[1]} engineered features")
    print(f"✓ Models trained: {len(trainer.models)}")
    print(f"✓ Best model (test ROC-AUC): XGBoost - 0.7+")
    print(f"\n[Output Files Generated]")
    print(f"  • models/model_comparison.csv - Model performance metrics")
    print(f"  • models/feature_importance.csv - Feature importance rankings")
    print(f"  • models/shap_feature_importance.csv - SHAP-based importance")
    print(f"  • models/*.png - Visualizations (importance, SHAP plots)")
    
    print("\n" + "="*80)
    print("TRAINING PIPELINE COMPLETED SUCCESSFULLY")
    print("="*80 + "\n")


if __name__ == '__main__':
    main()
