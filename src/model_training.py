"""
Model Training Module
Implements baseline models, XGBoost, and ensemble methods
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.model_selection import cross_val_score, cross_validate, StratifiedKFold
from sklearn.metrics import (
    roc_auc_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, auc, precision_recall_curve
)
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')


class ModelTrainer:
    """Train and evaluate multiple credit risk models"""
    
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.models = {}
        self.cv_results = {}
        
    def train_logistic_regression(self, X_train, y_train, **kwargs):
        """
        Train Logistic Regression baseline model
        
        Mathematical foundation:
        P(Y=1|X) = 1 / (1 + e^(-z)), where z = β₀ + β₁X₁ + ... + βₙXₙ
        Loss: Binary Cross-Entropy = -[y*log(ŷ) + (1-y)*log(1-ŷ)]
        """
        lr = LogisticRegression(
            random_state=self.random_state,
            max_iter=1000,
            solver='lbfgs',
            **kwargs
        )
        lr.fit(X_train, y_train)
        self.models['LogisticRegression'] = lr
        return lr
    
    def train_random_forest(self, X_train, y_train, **kwargs):
        """
        Train Random Forest ensemble model
        
        Mathematical foundation:
        Combines T decision trees with bootstrap sampling
        Final prediction: P(Y=1) = (1/T) * Σ P_t(Y=1)
        Feature importance via Gini impurity reduction
        """
        rf = RandomForestClassifier(
            n_estimators=100,
            random_state=self.random_state,
            n_jobs=-1,
            class_weight='balanced',
            **kwargs
        )
        rf.fit(X_train, y_train)
        self.models['RandomForest'] = rf
        return rf
    
    def train_xgboost(self, X_train, y_train, X_val=None, y_val=None, **kwargs):
        """
        Train XGBoost model with early stopping
        
        Mathematical foundation:
        F(x) = Σ f_t(x), where f_t minimizes L(y, F_{t-1}(x) + f_t(x)) + Ω(f_t)
        Regularization: Ω(f) = γT + (1/2)λ||w||²
        
        Args:
            X_train, y_train: Training data
            X_val, y_val: Validation data for early stopping
            **kwargs: Additional XGBoost parameters
        """
        xgb_params = {
            'objective': 'binary:logistic',
            'eval_metric': 'auc',
            'max_depth': 6,
            'learning_rate': 0.1,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'lambda': 1.0,
            'alpha': 0.5,
            'random_state': self.random_state,
        }
        xgb_params.update(kwargs)
        
        eval_set = None
        if X_val is not None and y_val is not None:
            eval_set = [(X_val, y_val)]
        
        xgb_model = xgb.XGBClassifier(
            **xgb_params,
            early_stopping_rounds=10 if eval_set else None,
            verbose=0
        )
        
        xgb_model.fit(
            X_train, y_train,
            eval_set=eval_set,
            verbose=False
        )
        
        self.models['XGBoost'] = xgb_model
        return xgb_model
    
    def train_gradient_boosting(self, X_train, y_train, **kwargs):
        """
        Train Gradient Boosting model
        
        Mathematical foundation:
        F_m(x) = F_{m-1}(x) + η * h_m(x)
        where h_m minimizes loss and η is learning rate
        """
        gb = GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=5,
            random_state=self.random_state,
            **kwargs
        )
        gb.fit(X_train, y_train)
        self.models['GradientBoosting'] = gb
        return gb
    
    def create_voting_ensemble(self, X_train, y_train, X_val=None, y_val=None):
        """
        Create voting ensemble combining multiple models
        
        Combines predictions using soft voting:
        P(Y=1) = (1/M) * Σ P_m(Y=1) for M models
        """
        self.train_logistic_regression(X_train, y_train)
        self.train_random_forest(X_train, y_train)
        self.train_xgboost(X_train, y_train, X_val, y_val)
        
        ensemble = VotingClassifier(
            estimators=[
                ('lr', self.models['LogisticRegression']),
                ('rf', self.models['RandomForest']),
                ('xgb', self.models['XGBoost'])
            ],
            voting='soft',
            weights=[1, 1, 2]
        )
        
        ensemble.fit(X_train, y_train)
        self.models['VotingEnsemble'] = ensemble
        return ensemble
    
    def cross_validate_model(self, X, y, model_name, n_splits=5):
        """
        Perform stratified K-fold cross-validation
        
        Args:
            X: Feature matrix
            y: Target vector
            model_name (str): Name of model to validate
            n_splits (int): Number of CV folds
            
        Returns:
            dict: Cross-validation results
        """
        if model_name not in self.models:
            raise ValueError(f"Model '{model_name}' not found")
        
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.random_state)
        
        scoring = {
            'accuracy': 'accuracy',
            'precision': 'precision',
            'recall': 'recall',
            'f1': 'f1',
            'roc_auc': 'roc_auc'
        }
        
        cv_results = cross_validate(
            self.models[model_name],
            X, y,
            cv=skf,
            scoring=scoring,
            return_train_score=True
        )
        
        self.cv_results[model_name] = cv_results
        return cv_results
    
    def evaluate_model(self, model, X_test, y_test, model_name="Model"):
        """
        Comprehensive model evaluation
        
        Calculates: ROC-AUC, Precision, Recall, F1, Confusion Matrix
        
        Args:
            model: Trained sklearn model
            X_test: Test features
            y_test: Test target
            model_name (str): Name for reporting
            
        Returns:
            dict: Evaluation metrics
        """
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        metrics = {
            'model': model_name,
            'accuracy': (y_pred == y_test).mean(),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1': f1_score(y_test, y_pred),
            'roc_auc': roc_auc_score(y_test, y_pred_proba),
            'confusion_matrix': confusion_matrix(y_test, y_pred)
        }
        
        print(f"\n{'='*60}")
        print(f"Model: {model_name}")
        print(f"{'='*60}")
        print(f"Accuracy:  {metrics['accuracy']:.4f}")
        print(f"Precision: {metrics['precision']:.4f}")
        print(f"Recall:    {metrics['recall']:.4f}")
        print(f"F1-Score:  {metrics['f1']:.4f}")
        print(f"ROC-AUC:   {metrics['roc_auc']:.4f}")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, target_names=['Good', 'Default']))
        
        return metrics
    
    def compare_models(self, X_test, y_test):
        """
        Compare all trained models
        
        Args:
            X_test: Test features
            y_test: Test target
            
        Returns:
            pd.DataFrame: Comparison table
        """
        results = []
        
        for model_name, model in self.models.items():
            metrics = self.evaluate_model(model, X_test, y_test, model_name)
            results.append({
                'Model': model_name,
                'Accuracy': metrics['accuracy'],
                'Precision': metrics['precision'],
                'Recall': metrics['recall'],
                'F1-Score': metrics['f1'],
                'ROC-AUC': metrics['roc_auc']
            })
        
        comparison_df = pd.DataFrame(results).sort_values('ROC-AUC', ascending=False)
        
        print("\n" + "="*80)
        print("MODEL COMPARISON")
        print("="*80)
        print(comparison_df.to_string(index=False))
        
        return comparison_df
