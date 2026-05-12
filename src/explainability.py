"""
Explainability Module
SHAP values, feature importance, and model interpretation
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import shap
import warnings
warnings.filterwarnings('ignore')


class ModelExplainability:
    """Explain model predictions using SHAP and feature importance"""
    
    def __init__(self, model, X_train, feature_names=None):
        """
        Initialize explainability analyzer
        
        Args:
            model: Trained sklearn/xgboost model
            X_train: Training data for SHAP background
            feature_names: List of feature names
        """
        self.model = model
        self.X_train = X_train
        self.feature_names = feature_names or [f"Feature_{i}" for i in range(X_train.shape[1])]
        self.explainer = None
        self.shap_values = None
        
    def calculate_shap_values(self, X_sample=None, max_samples=100):
        """
        Calculate SHAP values using KernelExplainer
        
        SHAP (SHapley Additive exPlanations) provides game-theoretic approach
        to explain predictions: f(x) = E[f(X)] + Σ φᵢ(x)
        
        Args:
            X_sample: Sample to explain (uses train data if None)
            max_samples: Background samples for efficiency
            
        Returns:
            np.ndarray: SHAP values
        """
        if X_sample is None:
            X_sample = self.X_train.iloc[:min(50, len(self.X_train))]
        
        X_bg = self.X_train.iloc[:min(max_samples, len(self.X_train))]
        
        print("Calculating SHAP values...")
        self.explainer = shap.KernelExplainer(
            model=lambda x: self.model.predict_proba(x)[:, 1],
            data=X_bg
        )
        
        self.shap_values = self.explainer.shap_values(X_sample)
        
        return self.shap_values
    
    def get_feature_importance(self):
        """
        Extract feature importance from model
        
        For tree-based models: Importance = Σ gain when feature splits
        For linear models: Importance = |coefficient| * std(feature)
        
        Returns:
            pd.DataFrame: Features ranked by importance
        """
        importance_dict = {}
        
        if hasattr(self.model, 'feature_importances_'):
            importance_dict = dict(zip(
                self.feature_names,
                self.model.feature_importances_
            ))
        elif hasattr(self.model, 'coef_'):
            importance_dict = dict(zip(
                self.feature_names,
                np.abs(self.model.coef_[0])
            ))
        
        importance_df = pd.DataFrame(
            list(importance_dict.items()),
            columns=['Feature', 'Importance']
        ).sort_values('Importance', ascending=False)
        
        return importance_df
    
    def plot_feature_importance(self, top_n=15, figsize=(10, 6)):
        """Plot top N important features"""
        importance_df = self.get_feature_importance()
        top_features = importance_df.head(top_n)
        
        plt.figure(figsize=figsize)
        sns.barplot(data=top_features, x='Importance', y='Feature', palette='viridis')
        plt.title(f'Top {top_n} Feature Importance')
        plt.tight_layout()
        plt.savefig('models/feature_importance.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Feature importance plot saved to models/feature_importance.png")
        return top_features
    
    def plot_shap_summary(self, plot_type='bar', figsize=(12, 8)):
        """
        Plot SHAP summary
        
        Args:
            plot_type: 'bar' or 'beeswarm'
            figsize: Figure size
        """
        if self.shap_values is None:
            print("SHAP values not calculated. Call calculate_shap_values() first.")
            return
        
        plt.figure(figsize=figsize)
        
        if plot_type == 'bar':
            shap.summary_plot(
                self.shap_values,
                self.X_train.iloc[:len(self.shap_values)],
                feature_names=self.feature_names,
                plot_type="bar",
                show=False
            )
        else:
            shap.summary_plot(
                self.shap_values,
                self.X_train.iloc[:len(self.shap_values)],
                feature_names=self.feature_names,
                plot_type="dot",
                show=False
            )
        
        plt.tight_layout()
        plt.savefig(f'models/shap_summary_{plot_type}.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"SHAP {plot_type} plot saved to models/shap_summary_{plot_type}.png")
    
    def plot_shap_dependence(self, feature_idx=0, figsize=(10, 6)):
        """
        Plot SHAP dependence for specific feature
        
        Shows relationship between feature value and SHAP impact
        """
        if self.shap_values is None:
            print("SHAP values not calculated. Call calculate_shap_values() first.")
            return
        
        plt.figure(figsize=figsize)
        shap.dependence_plot(
            feature_idx,
            self.shap_values,
            self.X_train.iloc[:len(self.shap_values)],
            feature_names=self.feature_names,
            show=False
        )
        
        plt.tight_layout()
        plt.savefig(f'models/shap_dependence_{feature_idx}.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"SHAP dependence plot saved to models/shap_dependence_{feature_idx}.png")
    
    def plot_shap_force(self, instance_idx=0):
        """Plot SHAP force plot for individual prediction"""
        if self.shap_values is None:
            print("SHAP values not calculated. Call calculate_shap_values() first.")
            return
        
        shap.force_plot(
            self.explainer.expected_value,
            self.shap_values[instance_idx],
            self.X_train.iloc[instance_idx],
            feature_names=self.feature_names,
            matplotlib=True,
            show=False
        )
        
        plt.tight_layout()
        plt.savefig(f'models/shap_force_{instance_idx}.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"SHAP force plot saved to models/shap_force_{instance_idx}.png")
    
    def get_shap_summary_stats(self):
        """Get summary statistics of SHAP values"""
        if self.shap_values is None:
            print("SHAP values not calculated. Call calculate_shap_values() first.")
            return None
        
        mean_abs_shap = np.mean(np.abs(self.shap_values), axis=0)
        
        summary_df = pd.DataFrame({
            'Feature': self.feature_names,
            'Mean_Abs_SHAP': mean_abs_shap
        }).sort_values('Mean_Abs_SHAP', ascending=False)
        
        return summary_df
