"""
Data Preprocessing Module
Handles loading, cleaning, and feature engineering for credit risk data
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from scipy.stats import chi2_contingency
import warnings
warnings.filterwarnings('ignore')


class DataPreprocessor:
    """Comprehensive data preprocessing pipeline for credit risk assessment"""
    
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.label_encoders = {}
        
    def load_german_credit(self, filepath):
        """
        Load German Credit dataset
        
        Returns:
            pd.DataFrame: Preprocessed dataframe with features and target
        """
        # Feature names from UCI documentation
        feature_names = [
            'Status_existing_checking_acc', 'Duration_months', 'Credit_history',
            'Purpose', 'Credit_amount', 'Savings_account', 'Employment_years',
            'Installment_rate', 'Personal_status_gender', 'Debtors_guarantors',
            'Present_residence', 'Property', 'Age', 'Other_installments',
            'Housing', 'Existing_credits', 'Job', 'Dependents', 'Telephone',
            'Foreign_worker', 'Credit_status'
        ]
        
        df = pd.read_csv(filepath, sep=' ', header=None, names=feature_names)
        
        # Target: 1=Good, 2=Bad
        df['Default'] = (df['Credit_status'] == 2).astype(int)
        df = df.drop('Credit_status', axis=1)
        
        return df
    
    def handle_missing_values(self, df, strategy='mean'):
        """
        Handle missing values with specified strategy
        
        Args:
            df (pd.DataFrame): Input dataframe
            strategy (str): 'mean', 'median', or 'drop'
            
        Returns:
            pd.DataFrame: Dataframe with missing values handled
        """
        missing_cols = df.columns[df.isnull().any()].tolist()
        
        if missing_cols:
            print(f"Handling missing values in columns: {missing_cols}")
            
            if strategy == 'mean':
                df[missing_cols] = df[missing_cols].fillna(df[missing_cols].mean())
            elif strategy == 'median':
                df[missing_cols] = df[missing_cols].fillna(df[missing_cols].median())
            elif strategy == 'drop':
                df = df.dropna()
        
        return df
    
    def detect_outliers(self, df, numeric_cols, threshold=3):
        """
        Detect outliers using Z-score method
        
        Args:
            df (pd.DataFrame): Input dataframe
            numeric_cols (list): Numeric column names
            threshold (float): Z-score threshold
            
        Returns:
            pd.Series: Boolean mask of outliers
        """
        from scipy.stats import zscore
        z_scores = np.abs(zscore(df[numeric_cols].fillna(df[numeric_cols].mean())))
        return (z_scores > threshold).any(axis=1)
    
    def binning_features(self, df, binning_config):
        """
        Apply binning to numeric features (for WoE encoding preparation)
        
        Args:
            df (pd.DataFrame): Input dataframe
            binning_config (dict): Binning configuration {column: n_bins}
            
        Returns:
            pd.DataFrame: Dataframe with binned features
        """
        df_binned = df.copy()
        
        for col, n_bins in binning_config.items():
            if col in df_binned.columns:
                df_binned[f'{col}_binned'] = pd.qcut(
                    df_binned[col], 
                    q=n_bins, 
                    labels=False, 
                    duplicates='drop'
                )
        
        return df_binned
    
    def calculate_woe(self, df, feature_col, target_col='Default'):
        """
        Calculate Weight of Evidence (WoE) for a categorical feature
        
        Mathematical formula:
        WoE = ln(% of events / % of non-events)
        IV = Σ (% of events - % of non-events) × WoE
        
        Args:
            df (pd.DataFrame): Input dataframe
            feature_col (str): Feature column name
            target_col (str): Target column name (binary)
            
        Returns:
            dict: WoE mapping {category: woe_value}
        """
        # Create contingency table
        contingency = pd.crosstab(df[feature_col], df[target_col])
        
        if contingency.shape[1] < 2:
            return {}
        
        # Calculate event and non-event percentages
        events = contingency.iloc[:, 1]
        non_events = contingency.iloc[:, 0]
        
        total_events = events.sum()
        total_non_events = non_events.sum()
        
        # Calculate WoE
        woe_dict = {}
        for category in contingency.index:
            pct_events = events[category] / total_events if total_events > 0 else 0
            pct_non_events = non_events[category] / total_non_events if total_non_events > 0 else 0
            
            # Add small constant to avoid log(0)
            pct_events = max(pct_events, 0.0001)
            pct_non_events = max(pct_non_events, 0.0001)
            
            woe_dict[category] = np.log(pct_events / pct_non_events)
        
        return woe_dict
    
    def apply_woe_encoding(self, df, target_col='Default'):
        """
        Apply WoE encoding to categorical features
        
        Args:
            df (pd.DataFrame): Input dataframe
            target_col (str): Target column name
            
        Returns:
            pd.DataFrame: Dataframe with WoE encoded features
        """
        df_woe = df.copy()
        categorical_cols = df_woe.select_dtypes(include=['object']).columns
        
        for col in categorical_cols:
            if col != target_col:
                woe_map = self.calculate_woe(df_woe, col, target_col)
                if woe_map:
                    df_woe[f'{col}_woe'] = df_woe[col].map(woe_map)
                    df_woe = df_woe.drop(col, axis=1)
        
        return df_woe
    
    def encode_categorical(self, df, categorical_cols=None, fit=True):
        """
        Label encode categorical variables
        
        Args:
            df (pd.DataFrame): Input dataframe
            categorical_cols (list): Columns to encode
            fit (bool): Whether to fit new encoders
            
        Returns:
            pd.DataFrame: Dataframe with encoded features
        """
        df_encoded = df.copy()
        
        if categorical_cols is None:
            categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
        
        for col in categorical_cols:
            if col in df_encoded.columns:
                if fit:
                    self.label_encoders[col] = LabelEncoder()
                    df_encoded[col] = self.label_encoders[col].fit_transform(
                        df_encoded[col].astype(str)
                    )
                else:
                    if col in self.label_encoders:
                        df_encoded[col] = self.label_encoders[col].transform(
                            df_encoded[col].astype(str)
                        )
        
        return df_encoded
    
    def scale_features(self, df, numeric_cols, fit=True):
        """
        Scale numeric features using StandardScaler
        
        Args:
            df (pd.DataFrame): Input dataframe
            numeric_cols (list): Numeric column names
            fit (bool): Whether to fit the scaler
            
        Returns:
            pd.DataFrame: Dataframe with scaled features
        """
        df_scaled = df.copy()
        
        if fit:
            df_scaled[numeric_cols] = self.scaler.fit_transform(df_scaled[numeric_cols])
        else:
            df_scaled[numeric_cols] = self.scaler.transform(df_scaled[numeric_cols])
        
        return df_scaled
    
    def calculate_information_value(self, df, feature_col, target_col='Default'):
        """
        Calculate Information Value (IV) - measure of predictive power
        
        Args:
            df (pd.DataFrame): Input dataframe
            feature_col (str): Feature column name
            target_col (str): Target column name
            
        Returns:
            float: Information Value
        """
        woe_dict = self.calculate_woe(df, feature_col, target_col)
        
        if not woe_dict:
            return 0
        
        contingency = pd.crosstab(df[feature_col], df[target_col])
        events = contingency.iloc[:, 1]
        non_events = contingency.iloc[:, 0]
        
        total_events = events.sum()
        total_non_events = non_events.sum()
        
        iv = 0
        for category in contingency.index:
            pct_events = events[category] / total_events if total_events > 0 else 0
            pct_non_events = non_events[category] / total_non_events if total_non_events > 0 else 0
            
            pct_events = max(pct_events, 0.0001)
            pct_non_events = max(pct_non_events, 0.0001)
            
            iv += (pct_events - pct_non_events) * np.log(pct_events / pct_non_events)
        
        return iv
    
    def feature_selection(self, df, target_col='Default', iv_threshold=0.1):
        """
        Select features based on Information Value
        
        Args:
            df (pd.DataFrame): Input dataframe
            target_col (str): Target column name
            iv_threshold (float): Minimum IV threshold
            
        Returns:
            dict: Feature names with their IV values
        """
        feature_iv = {}
        categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
        
        for col in categorical_cols:
            if col != target_col:
                iv = self.calculate_information_value(df, col, target_col)
                feature_iv[col] = iv
        
        # Filter features above threshold
        selected_features = {k: v for k, v in feature_iv.items() if v >= iv_threshold}
        
        return selected_features
